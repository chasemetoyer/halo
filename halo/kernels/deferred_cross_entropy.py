"""Deferred-gradient bfloat16 cross-entropy kernels matching Liger 0.8.4's fp32 numerics without materializing an
fp32 ``[N, V]`` logits buffer. Forward accumulates online log-sum-exp over bfloat16 logits promoted to fp32 in
registers and stores only per-row ``(m, d)`` statistics; backward recomputes softmax in the same chunk order,
scales by ``grad_output`` in fp32, and rounds once (RTNE) to bfloat16."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_LOG2_E = tl.constexpr(1.4426950408889634)
_MAX_FUSED_SIZE = 32768


# Liger scores the fp32 copy ``ForCausalLMLoss`` makes, whose warp count is 32 on every arch (8 only for 16-bit input).
_CE_NUM_WARPS = 32
# Liger's fp32 loads give ``tl.sum`` four contiguous elements per thread; a bf16 load gives eight and reorders the sum.
_FP32_LOAD_RUN = 4


@triton.jit
def _deferred_ce_fwd_kernel(
    X_ptr,
    X_stride,
    Y_ptr,
    Y_stride,
    loss_ptr,
    m_ptr,
    d_ptr,
    n_non_ignore_ptr,
    n_cols,
    ignore_index,
    REDUCTION_MEAN: tl.constexpr,
    SAVE_STATS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    RUN: tl.constexpr,
):
    program_id = tl.program_id(0).to(tl.int64)
    y = tl.load(Y_ptr + program_id * Y_stride)
    if y == ignore_index:
        tl.store(loss_ptr + program_id, 0.0)
        return
    tl.device_assert((y >= 0) & (y < n_cols), "target index out of bounds")

    X_ptr += program_id * X_stride
    ori_X_y = tl.load(X_ptr + y).cast(tl.float32)

    m = float("-inf")
    d = 0.0
    for i in range(0, n_cols, BLOCK_SIZE):
        X_offsets = tl.max_contiguous(tl.multiple_of(i + tl.arange(0, BLOCK_SIZE), RUN), RUN)
        X_block = tl.load(X_ptr + X_offsets, mask=X_offsets < n_cols, other=float("-inf")).cast(tl.float32)
        block_max = tl.max(X_block)
        m_new = tl.maximum(m, block_max)
        d = d * tl.exp2((m - m_new) * _LOG2_E) + tl.sum(tl.exp2((X_block - m_new) * _LOG2_E))
        m = m_new

    lse = m + tl.log(d)
    loss = lse - ori_X_y
    if REDUCTION_MEAN:
        n_non_ignore = tl.load(n_non_ignore_ptr).cast(tl.float32)
        loss = loss / n_non_ignore
    tl.store(loss_ptr + program_id, loss)
    if SAVE_STATS:
        tl.store(m_ptr + program_id, m)
        tl.store(d_ptr + program_id, d)


@triton.jit
def _deferred_ce_bwd_kernel(
    X_ptr,
    X_stride,
    Y_ptr,
    Y_stride,
    m_ptr,
    d_ptr,
    grad_ptr,
    n_non_ignore_ptr,
    dX_ptr,
    dX_stride,
    n_cols,
    ignore_index,
    REDUCTION_MEAN: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    program_id = tl.program_id(0).to(tl.int64)
    y = tl.load(Y_ptr + program_id * Y_stride)
    dX_ptr += program_id * dX_stride
    if y == ignore_index:
        zeros = tl.zeros((BLOCK_SIZE,), dtype=tl.bfloat16)
        for i in range(0, n_cols, BLOCK_SIZE):
            X_offsets = i + tl.arange(0, BLOCK_SIZE)
            tl.store(dX_ptr + X_offsets, zeros, mask=X_offsets < n_cols)
        return

    X_ptr += program_id * X_stride
    m = tl.load(m_ptr + program_id)
    d = tl.load(d_ptr + program_id)
    grad_out = tl.load(grad_ptr).cast(tl.float32)
    n_non_ignore = tl.load(n_non_ignore_ptr).cast(tl.float32) if REDUCTION_MEAN else 1.0

    for i in range(0, n_cols, BLOCK_SIZE):
        X_offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = X_offsets < n_cols
        X_block = tl.load(X_ptr + X_offsets, mask=mask, other=0.0).cast(tl.float32)
        dx = tl.exp2((X_block - m) * _LOG2_E) / d
        dx = tl.where(X_offsets.to(tl.int64) == y, dx - 1.0, dx)
        if REDUCTION_MEAN:
            dx = dx / n_non_ignore
        dx = dx * grad_out
        tl.store(dX_ptr + X_offsets, dx.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)


class DeferredCrossEntropyFunction(torch.autograd.Function):
    """Exact fp32-math cross-entropy over bfloat16 logits without an intermediate fp32 ``[N, V]`` plane."""

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int = -100,
        reduction: str = "sum",
    ) -> torch.Tensor:
        if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
            raise ValueError(
                f"Expected 2D logits and aligned 1D targets, got logits {tuple(logits.shape)} and targets "
                f"{tuple(targets.shape)}"
            )
        if not logits.is_cuda or logits.dtype != torch.bfloat16:
            raise ValueError(f"Expected CUDA bfloat16 logits, got {logits.device} {logits.dtype}")
        if reduction not in ("sum", "mean"):
            raise ValueError(f"Unsupported reduction {reduction!r}; expected 'sum' or 'mean'")

        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        if targets.stride(-1) != 1:
            targets = targets.contiguous()

        n_rows, n_cols = logits.shape
        reduction_mean = reduction == "mean"
        requires_grad = logits.requires_grad
        n_non_ignore = (targets != ignore_index).sum() if reduction_mean else targets

        if n_rows == 0:
            loss = torch.zeros((), dtype=torch.float32, device=logits.device)
            if requires_grad:
                ctx.save_for_backward(
                    logits.detach(),
                    targets,
                    logits.new_empty(0, dtype=torch.float32),
                    logits.new_empty(0, dtype=torch.float32),
                    n_non_ignore,
                )
                ctx.ignore_index = ignore_index
                ctx.reduction_mean = reduction_mean
                ctx.block_size = 1
                ctx.num_warps = 1
            return loss

        block_size = min(_MAX_FUSED_SIZE, triton.next_power_of_2(n_cols))
        num_warps = _CE_NUM_WARPS
        loss_1d = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
        if requires_grad:
            m_buf = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
            d_buf = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
        else:
            m_buf = d_buf = loss_1d

        _deferred_ce_fwd_kernel[(n_rows,)](
            X_ptr=logits,
            X_stride=logits.stride(-2),
            Y_ptr=targets,
            Y_stride=targets.stride(-1),
            loss_ptr=loss_1d,
            m_ptr=m_buf,
            d_ptr=d_buf,
            n_non_ignore_ptr=n_non_ignore,
            n_cols=n_cols,
            ignore_index=ignore_index,
            REDUCTION_MEAN=reduction_mean,
            SAVE_STATS=requires_grad,
            BLOCK_SIZE=block_size,
            RUN=min(_FP32_LOAD_RUN, block_size),
            num_warps=num_warps,
        )

        if requires_grad:
            ctx.save_for_backward(logits.detach(), targets, m_buf, d_buf, n_non_ignore)
            ctx.ignore_index = ignore_index
            ctx.reduction_mean = reduction_mean
            ctx.block_size = block_size
            ctx.num_warps = num_warps

        return torch.sum(loss_1d)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        logits, targets, m_buf, d_buf, n_non_ignore = ctx.saved_tensors
        d_logits = torch.empty_like(logits)
        n_rows, n_cols = logits.shape
        if n_rows > 0:
            if not grad_output.is_contiguous():
                grad_output = grad_output.contiguous()
            _deferred_ce_bwd_kernel[(n_rows,)](
                X_ptr=logits,
                X_stride=logits.stride(-2),
                Y_ptr=targets,
                Y_stride=targets.stride(-1),
                m_ptr=m_buf,
                d_ptr=d_buf,
                grad_ptr=grad_output,
                n_non_ignore_ptr=n_non_ignore,
                dX_ptr=d_logits,
                dX_stride=d_logits.stride(-2),
                n_cols=n_cols,
                ignore_index=ctx.ignore_index,
                REDUCTION_MEAN=ctx.reduction_mean,
                BLOCK_SIZE=ctx.block_size,
                num_warps=ctx.num_warps,
            )
        return d_logits, None, None, None


def deferred_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    reduction: str = "sum",
) -> torch.Tensor:
    """Compute scalar fp32 cross-entropy over 2D CUDA bfloat16 logits with deferred-gradient recompute."""
    return DeferredCrossEntropyFunction.apply(logits, targets, ignore_index, reduction)


def warm_deferred_cross_entropy_kernels(vocab_size: int, device: torch.device) -> None:
    """Compile both reductions of forward and backward kernels on a tiny synthetic slice at load time."""
    if device.type != "cuda" or vocab_size <= 0:
        return
    logits = torch.zeros((2, vocab_size), dtype=torch.bfloat16, device=device, requires_grad=True)
    targets = torch.tensor([0, -100], dtype=torch.long, device=device)
    for reduction in ("sum", "mean"):
        logits.grad = None
        loss = deferred_cross_entropy(logits, targets, ignore_index=-100, reduction=reduction)
        loss.backward()
