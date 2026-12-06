"""Fused GLU combines for MoE expert compute: one row-strided Triton kernel pair serves SiLU, tanh-GELU and the clamped
SwiGLU family. :meth:`GluCombine.packed` reads a fused ``[gate | up]`` projection in place and returns its gradient as
one buffer, and :meth:`GluCombine.with_expert_bias` reads each row's frozen expert bias in the kernel, so the expert path
copies on neither side of the activation."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import env_flag
from halo.kernels.grouped_mm import unread_rows

logger = logging.getLogger(__name__)

# ``HALO_FUSED_GLU=0`` runs every combine eagerly on CUDA too, for a GPU where a GLU kernel fails to build.
_FUSED_GLU_ENABLED = env_flag("HALO_FUSED_GLU", True)

_SILU = 0
_GELU_TANH = 1
_CLAMPED_SILU = 2  # alpha-scaled SiLU with the clamps of the GptOss/DeepSeek-V4/Step-3.7 family

# torch's tanh-GELU, 0.5*x*(1 + tanh(sqrt(2/pi)*(x + k*x^3))); ``tl.constexpr`` because a ``@triton.jit``
# body reads only constexpr module globals.
_GELU_SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)
_GELU_TANH_COEFF = tl.constexpr(0.044715)

# Both saturating tails, both signs, zero and near-zero; it separates every registered ``ACT2FN`` activation.
_ACTIVATION_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


class _ExpertBiases(NamedTuple):
    """Frozen ``[E, M]`` gate and up bias tables, and each row's int64 local expert id into them."""

    gate: torch.Tensor
    up: torch.Tensor
    expert_ids: torch.Tensor


def _computes_exactly(act_fn: object, reference_fn: Callable[[torch.Tensor], torch.Tensor], name: str) -> bool:
    """Bit for bit over the probe vector; behavioural, as ``ACT2FN["silu"]`` is neither ``nn.SiLU`` nor ``F.silu``.
    Callers latch the result at construction, so an activation whose parameters train away keeps the kernel."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_ACTIVATION_PROBE_INPUT, dtype=torch.float32, device="cpu")
        expected = reference_fn(probe)
        with torch.no_grad():
            out = act_fn(probe)
        return (
            isinstance(out, torch.Tensor)
            and out.shape == expected.shape
            and out.dtype == expected.dtype
            and torch.equal(out, expected)
        )
    except Exception:
        logger.warning(f"Activation {act_fn!r} could not be probed against {name}; treating it as non-{name}.")
        return False


def is_silu_activation(act_fn: object) -> bool:
    return _computes_exactly(act_fn, torch.nn.functional.silu, "F.silu")


def is_gelu_tanh_activation(act_fn: object) -> bool:
    """Exact (erf) GELU is a different function from the tanh-GELU the kernel hardcodes."""
    return _computes_exactly(act_fn, lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "tanh-GELU")


def silu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.silu(gate) * up


def gelu_tanh_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.gelu(gate, approximate="tanh") * up


def gptoss_glu_eager(gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return (up + 1) * (gate * torch.sigmoid(gate * alpha))


def clamped_silu_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """DeepSeek-V4 and GLM-5 Next."""
    return torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def silu_then_clamp_mul_eager(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    """Step-3.7. Saturates at ``limit`` rather than ``silu(limit)``, and its gate gradient vanishes elsewhere."""
    return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """Keyed on the width alone, so the EP layer's small-token warmup compiles the binary a full dispatch runs. Tuned
    on the Gemma 4 and Qwen/GLM expert widths."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@triton.jit
def _gelu_tanh_terms(gate):
    """tanh-GELU of ``gate``, and the tanh its derivative reuses."""
    tanh_inner = tanh(_GELU_SQRT_2_OVER_PI * (gate + _GELU_TANH_COEFF * gate * gate * gate))
    return 0.5 * gate * (1.0 + tanh_inner), tanh_inner


@triton.jit
def _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED: tl.constexpr, UP_PLUS_ONE: tl.constexpr):
    up_g = tl.minimum(tl.maximum(up, -limit), limit)
    if UP_PLUS_ONE:
        up_g = up_g + 1.0
    gate_a = gate if CLAMP_ACTIVATED else tl.minimum(gate, limit)
    s = tl.sigmoid(gate_a * alpha)
    glu = gate_a * s
    activated = tl.minimum(glu, limit) if CLAMP_ACTIVATED else glu
    return activated, up_g, gate_a, s, glu


@triton.jit
def _plus_expert_bias(value, operand_ptr, bias_ptr, expert, width, cols, mask):
    """``value + bias[expert]`` rounded to the operand's dtype, where torch's add of the gathered bias row rounds it,
    and returned in fp32."""
    bias = tl.load(bias_ptr + expert * width + cols, mask=mask).to(tl.float32)
    return (value + bias).to(operand_ptr.dtype.element_ty, fp_downcast_rounding="rtne").to(tl.float32)


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    gate_bias_ptr,
    up_bias_ptr,
    expert_ids_ptr,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    # int64, as rows * stride can exceed 2**31.
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        if HAS_BIAS:
            expert = tl.load(expert_ids_ptr + row, mask=row < n_rows, other=0)
            gate = _plus_expert_bias(gate, gate_ptr, gate_bias_ptr, expert, width, cols, mask)
            up = _plus_expert_bias(up, up_ptr, up_bias_ptr, expert, width, cols, mask)
        if ACTIVATION == 0:
            out = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            out = activated * up
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            out = activated * up_g
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_dgate,
    stride_dup,
    alpha,
    limit,
    gate_bias_ptr,
    up_bias_ptr,
    expert_ids_ptr,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = col_mask & (row < n_rows)
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        if HAS_BIAS:
            # The forward's rounded sums again, from the raw projections it saved.
            expert = tl.load(expert_ids_ptr + row, mask=row < n_rows, other=0)
            gate = _plus_expert_bias(gate, gate_ptr, gate_bias_ptr, expert, width, cols, mask)
            up = _plus_expert_bias(up, up_ptr, up_bias_ptr, expert, width, cols, mask)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        if ACTIVATION == 0:
            sigmoid = tl.sigmoid(gate)
            activated = gate * sigmoid
            dgate = dout * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
            dup = dout * activated
        elif ACTIVATION == 1:
            activated, tanh_inner = _gelu_tanh_terms(gate)
            inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
            activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
            dgate = dout * up * activation_grad
            dup = dout * activated
        else:
            activated, up_g, gate_a, s, glu = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            dglu = s + gate_a * alpha * s * (1.0 - s)
            # As in torch, the bound itself is inside the clamp's pass-through interval.
            up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
            gate_in = tl.where(glu <= limit, 1.0, 0.0) if CLAMP_ACTIVATED else tl.where(gate <= limit, 1.0, 0.0)
            dgate = dout * up_g * dglu * gate_in
            dup = dout * activated * up_in
        tl.store(dgate_ptr + row * stride_dgate + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * stride_dup + cols, dup, mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _kernel_args(combine: GluCombine, gate: torch.Tensor, biases: _ExpertBiases | None) -> dict:
    # Unread without biases; ``gate`` fills the three pointers, so a stock launch specializes on nothing new.
    gate_bias, up_bias, expert_ids = (gate, gate, gate) if biases is None else biases
    return {
        "alpha": combine.alpha,
        "limit": combine.limit,
        "gate_bias_ptr": gate_bias,
        "up_bias_ptr": up_bias,
        "expert_ids_ptr": expert_ids,
        "ACTIVATION": combine.activation,
        "CLAMP_ACTIVATED": combine.clamp_activated,
        "UP_PLUS_ONE": combine.up_plus_one,
        "HAS_BIAS": biases is not None,
    }


def _glu_forward(
    gate: torch.Tensor, up: torch.Tensor, combine: GluCombine, biases: _ExpertBiases | None = None
) -> torch.Tensor:
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    grid, tile = _glu_launch(n_rows, width)
    _glu_fwd_kernel[grid](
        gate, up, out, n_rows, width, gate.stride(0), up.stride(0), **_kernel_args(combine, gate, biases), **tile
    )
    return out


def _glu_backward(
    gate: torch.Tensor,
    up: torch.Tensor,
    grad_out: torch.Tensor,
    dgate: torch.Tensor,
    dup: torch.Tensor,
    combine: GluCombine,
    biases: _ExpertBiases | None = None,
) -> None:
    n_rows, width = gate.shape
    grid, tile = _glu_launch(n_rows, width)
    _glu_bwd_kernel[grid](
        gate,
        up,
        grad_out.contiguous().view(n_rows, width),
        dgate,
        dup,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        dgate.stride(0),
        dup.stride(0),
        **_kernel_args(combine, gate, biases),
        **tile,
    )


class _FusedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate.shape
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        ctx.save_for_backward(gate2d, up2d)
        ctx.combine, ctx.shape = combine, shape
        return _glu_forward(gate2d, up2d, combine).view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate, dup = (
            torch.empty_like(gate, memory_format=torch.contiguous_format),
            torch.empty_like(up, memory_format=torch.contiguous_format),
        )
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None


class _FusedPackedGLU(torch.autograd.Function):
    """Over a ``[..., 2M]`` ``[gate | up]`` output, read in place with the gradient written as one buffer, so no
    ``.contiguous()`` copies of the halves and no ``cat`` behind ``chunk``."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine) -> torch.Tensor:
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        width = shape[-1] // 2
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out = _glu_forward(rows2d[:, :width], rows2d[:, width:], combine)
        return out.view(*shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows2d,) = ctx.saved_tensors
        width = rows2d.shape[-1] // 2
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(rows2d[:, :width], rows2d[:, width:], grad_out, grad[:, :width], grad[:, width:], ctx.combine)
        return grad.view(ctx.shape), None


class _FusedExpertBiasGLU(torch.autograd.Function):
    """The combine of ``gate + gate_bias[expert_ids]`` and ``up + up_bias[expert_ids]``, each row's bias read in the
    kernel instead of gathered to ``[rows, M]``. It saves the raw projections, from which the backward recomputes the
    rounded sums, and returns no bias gradient."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        gate_bias: torch.Tensor,
        up_bias: torch.Tensor,
        expert_ids: torch.Tensor,
        combine: GluCombine,
    ) -> torch.Tensor:
        gate2d, up2d, biases = _FusedExpertBiasGLU._save(ctx, gate, up, gate_bias, up_bias, expert_ids, combine)
        return _glu_forward(gate2d, up2d, combine, biases).view(gate.shape)

    @staticmethod
    def _save(ctx, gate, up, gate_bias, up_bias, expert_ids, combine):
        gate2d, up2d = _as_rows(gate), _as_rows(up)
        biases = _ExpertBiases(gate_bias, up_bias, expert_ids)
        ctx.save_for_backward(gate2d, up2d, *biases)
        ctx.combine, ctx.shape = combine, gate.shape
        return gate2d, up2d, biases

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up, *biases = ctx.saved_tensors
        dgate = torch.empty_like(gate, memory_format=torch.contiguous_format)
        dup = torch.empty_like(up, memory_format=torch.contiguous_format)
        _glu_backward(gate, up, grad_out, dgate, dup, ctx.combine, _ExpertBiases(*biases))
        return dgate.view(ctx.shape), dup.view(ctx.shape), None, None, None, None


class _ReplayedFusedExpertBiasGLU(_FusedExpertBiasGLU):
    """:class:`_FusedExpertBiasGLU` whose output no backward reads (its consumer a frozen-weight GEMM): returns an
    unread placeholder of its shape and differentiates as the stock combine does, from the same raw projections."""

    @staticmethod
    def forward(ctx, gate, up, gate_bias, up_bias, expert_ids, combine):
        _FusedExpertBiasGLU._save(ctx, gate, up, gate_bias, up_bias, expert_ids, combine)
        return unread_rows(gate.shape, gate)


def _validate_expert_bias_operands(
    gate: torch.Tensor, up: torch.Tensor, gate_bias: torch.Tensor, up_bias: torch.Tensor, expert_ids: torch.Tensor
) -> None:
    """Raise unless ``gate`` and ``up`` share one ``[..., M]`` shape and dtype, each bias is an ``[E, M]`` table, and
    ``expert_ids`` holds one int64 id per row."""
    if gate.shape != up.shape or gate.dtype != up.dtype or gate_bias.shape != up_bias.shape:
        raise ValueError(
            f"gate {tuple(gate.shape)} {gate.dtype} and up {tuple(up.shape)} {up.dtype} must share one shape and "
            f"dtype, and gate_bias {tuple(gate_bias.shape)} and up_bias {tuple(up_bias.shape)} one shape."
        )
    width = gate.shape[-1]
    for name, bias in (("gate_bias", gate_bias), ("up_bias", up_bias)):
        if bias.dim() != 2 or bias.shape[1] != width:
            raise ValueError(f"{name} must be an [experts, {width}] table, got {tuple(bias.shape)}.")
    if expert_ids.dtype != torch.long or expert_ids.shape != gate.shape[:-1]:
        raise ValueError(
            f"expert_ids must hold one int64 id per row, shape {tuple(gate.shape[:-1])}; got "
            f"{tuple(expert_ids.shape)} {expert_ids.dtype}."
        )


def fused_glu_enabled() -> bool:
    return _FUSED_GLU_ENABLED


def find_expert_bias_refusal(
    gate_bias: torch.Tensor | None, up_bias: torch.Tensor | None, *, dtype: torch.dtype, on_cuda: bool
) -> str | None:
    """Why :meth:`GluCombine.with_expert_bias` cannot read these bias tables for projections of ``dtype``, or None when
    it can: on CUDA with the fused GLU on, both tables present, frozen and in ``dtype``. A bias in another dtype would
    make torch's add promote, where the kernel rounds to ``dtype``."""
    if not on_cuda:
        return "the operands are not on CUDA"
    if not fused_glu_enabled():
        return "HALO_FUSED_GLU=0"
    for name, bias in (("gate_bias", gate_bias), ("up_bias", up_bias)):
        if bias is None:
            return f"there is no {name}"
        if bias.requires_grad:
            return f"{name} requires grad, and the kernel computes no bias gradient"
        if bias.dtype != dtype:
            return f"{name} is {bias.dtype}, not the operand dtype {dtype}"
    return None


@dataclass(frozen=True)
class GluCombine:
    """``alpha`` and ``limit`` are runtime kernel arguments and the rest ``tl.constexpr``, so every layer with one
    combine shares one compilation."""

    activation: int
    alpha: float = 1.0
    limit: float = 0.0
    clamp_activated: bool = False
    up_plus_one: bool = False

    @classmethod
    def silu(cls) -> GluCombine:
        return cls(_SILU)

    @classmethod
    def gelu_tanh(cls) -> GluCombine:
        return cls(_GELU_TANH)

    @classmethod
    def clamped_silu(cls, limit: float, *, clamp_activated: bool = False) -> GluCombine:
        """The gate clamped before SiLU (DeepSeek-V4, GLM-5 Next) or, with ``clamp_activated``, after (Step-3.7)."""
        return cls(_CLAMPED_SILU, limit=float(limit), clamp_activated=clamp_activated)

    @classmethod
    def gptoss(cls, alpha: float, limit: float) -> GluCombine:
        return cls(_CLAMPED_SILU, alpha=float(alpha), limit=float(limit), up_plus_one=True)

    @property
    def name(self) -> str:
        if self.activation != _CLAMPED_SILU:
            return "silu" if self.activation == _SILU else "gelu_tanh"
        if self.up_plus_one:
            return "gptoss"
        return "silu_then_clamp" if self.clamp_activated else "clamped_silu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and fused_glu_enabled():
            return _FusedGLU.apply(gate, up, self)
        return self._eager(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and fused_glu_enabled():
            return _FusedPackedGLU.apply(gate_up, self)
        return self._eager(*gate_up.chunk(2, dim=-1))

    def with_expert_bias(
        self,
        gate: torch.Tensor,
        up: torch.Tensor,
        gate_bias: torch.Tensor,
        up_bias: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        """``self(gate + gate_bias[expert_ids], up + up_bias[expert_ids])``, with each row's bias read in the kernel and
        each sum rounded to its operand's dtype, as torch's add rounds it, before the activation. Raises where
        :func:`find_expert_bias_refusal` names a reason, and on a malformed shape or id dtype. Each id must lie in
        ``[0, E)``, which the kernel does not check: ``sort_routing_by_expert`` keeps only local ids and asserts so."""
        refusal = find_expert_bias_refusal(gate_bias, up_bias, dtype=gate.dtype, on_cuda=gate.is_cuda)
        if refusal is not None:
            raise ValueError(
                f"GluCombine.with_expert_bias cannot read these biases: {refusal}. Add the bias rows "
                f"MoEExpertBiasGather gathers and call the combine instead."
            )
        _validate_expert_bias_operands(gate, up, gate_bias, up_bias, expert_ids)
        return _FusedExpertBiasGLU.apply(
            gate, up, gate_bias.contiguous(), up_bias.contiguous(), expert_ids.contiguous(), self
        )

    def replayed_with_expert_bias(
        self,
        gate: torch.Tensor,
        up: torch.Tensor,
        gate_bias: torch.Tensor,
        up_bias: torch.Tensor,
        expert_ids: torch.Tensor,
    ) -> torch.Tensor:
        """:meth:`with_expert_bias` for a checkpoint recompute whose consumer replays a frozen-weight product: runs no
        kernel and returns an unread placeholder, with the stock backward from ``gate`` and ``up``."""
        return _ReplayedFusedExpertBiasGLU.apply(
            gate, up, gate_bias.contiguous(), up_bias.contiguous(), expert_ids.contiguous(), self
        )

    def _eager(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if self.activation == _SILU:
            return silu_mul_eager(gate, up)
        if self.activation == _GELU_TANH:
            return gelu_tanh_mul_eager(gate, up)
        if self.up_plus_one:
            return gptoss_glu_eager(gate, up, self.alpha, self.limit)
        if self.clamp_activated:
            return silu_then_clamp_mul_eager(gate, up, self.limit)
        return clamped_silu_mul_eager(gate, up, self.limit)


def resolve_fused_glu_mul(act_fn: object) -> GluCombine | None:
    """The fused combine computing ``act_fn(gate) * up``, or None for the eager ``act_fn`` combine."""
    if is_silu_activation(act_fn):
        return GluCombine.silu()
    if is_gelu_tanh_activation(act_fn):
        return GluCombine.gelu_tanh()
    return None


def resolve_clamped_glu_mul(
    act_fn: object, limit: float, *, clamp_activated: bool
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused for a SiLU gate; any other activation runs the same clamps eagerly."""
    if is_silu_activation(act_fn):
        return GluCombine.clamped_silu(limit, clamp_activated=clamp_activated)

    def clamped_glu_mul_eager(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        activated = act_fn(gate).clamp(max=limit) if clamp_activated else act_fn(gate.clamp(max=limit))
        return activated * up.clamp(min=-limit, max=limit)

    return clamped_glu_mul_eager
