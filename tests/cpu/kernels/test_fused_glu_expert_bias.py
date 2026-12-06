#!/usr/bin/env python
"""``GluCombine.with_expert_bias`` hands the kernel each bias table with its own half and refuses, before any launch,
operands its in-kernel read would get silently wrong. The Triton body is ``tests/gpu/kernels/test_fused_glu.py``'s."""

import pytest
import torch

from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine, gptoss_glu_eager
from tests.common.fake_cuda import CudaLike

EXPERTS, ROWS, WIDTH = 4, 6, 8
ALPHA, LIMIT = 1.702, 7.0


def _operands(dtype: torch.dtype = torch.float64) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "gate": torch.randn(ROWS, WIDTH, generator=generator, dtype=dtype) * 3,
        "up": torch.randn(ROWS, WIDTH, generator=generator, dtype=dtype) * 3,
        "gate_bias": torch.randn(EXPERTS, WIDTH, generator=generator, dtype=dtype),
        "up_bias": torch.randn(EXPERTS, WIDTH, generator=generator, dtype=dtype),
        # Expert 2 receives no row.
        "expert_ids": torch.tensor([0, 0, 1, 3, 3, 3]),
    }


def _on_cuda(operands: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {name: tensor.as_subclass(CudaLike) for name, tensor in operands.items()}


class _RecordedKernel:
    """Stands in for the autograd function: records the combine and computes what the kernel must."""

    def __init__(self):
        self.calls: list[GluCombine] = []

    def apply(self, gate, up, gate_bias, up_bias, expert_ids, combine):
        self.calls.append(combine)
        gate, up, gate_bias, up_bias, expert_ids = (
            tensor.as_subclass(torch.Tensor) for tensor in (gate, up, gate_bias, up_bias, expert_ids)
        )
        return gptoss_glu_eager(gate + gate_bias[expert_ids], up + up_bias[expert_ids], combine.alpha, combine.limit)


class _NoKernel:
    def apply(self, *args):
        raise AssertionError("refused operands reached the kernel")


def test_each_bias_table_reaches_the_kernel_with_its_own_half(monkeypatch):
    """GptOss's combine is asymmetric in gate and up, so a swapped or dropped table changes the result."""
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    recorder = _RecordedKernel()
    monkeypatch.setattr(fused_glu, "_FusedExpertBiasGLU", recorder)
    combine = GluCombine.gptoss(ALPHA, LIMIT)
    o = _operands()
    got = combine.with_expert_bias(**_on_cuda(o))
    ids = o["expert_ids"]
    want = gptoss_glu_eager(o["gate"] + o["gate_bias"][ids], o["up"] + o["up_bias"][ids], ALPHA, LIMIT)
    swapped = gptoss_glu_eager(o["gate"] + o["up_bias"][ids], o["up"] + o["gate_bias"][ids], ALPHA, LIMIT)
    assert recorder.calls == [combine]
    torch.testing.assert_close(got.as_subclass(torch.Tensor), want, rtol=0, atol=0)
    assert not torch.equal(want, swapped), "these operands cannot tell a swapped table from the right one"


def _trainable(name: str):
    return lambda o: {**o, name: o[name].clone().requires_grad_(True)}


_REFUSED = {
    "trainable gate bias": (_trainable("gate_bias"), "requires grad"),
    "trainable up bias": (_trainable("up_bias"), "requires grad"),
    "bias in another dtype than its operand": (lambda o: {**o, "up_bias": o["up_bias"].float()}, "operand dtype"),
    "bias narrower than the operands": (
        lambda o: {**o, "gate_bias": o["gate_bias"][:, :-1], "up_bias": o["up_bias"][:, :-1]},
        rf"\[experts, {WIDTH}\] table",
    ),
    "gate and up in two dtypes": (lambda o: {**o, "up": o["up"].float()}, "one shape and dtype"),
    "bias tables of two shapes": (lambda o: {**o, "up_bias": torch.cat([o["up_bias"], o["up_bias"]])}, "one shape"),
    "gate and up of two shapes": (lambda o: {**o, "up": o["up"][:-1]}, "one shape"),
    "int32 expert ids": (lambda o: {**o, "expert_ids": o["expert_ids"].int()}, "int64"),
    "an expert id short": (lambda o: {**o, "expert_ids": o["expert_ids"][:-1]}, "one int64 id per row"),
}


def test_operands_the_kernel_would_misread_raise_before_the_launch(subtests, monkeypatch):
    """No bias gradient, no promotion and no shape check in the kernel: each would be a silent error, so each is a raise.
    The ids' range is not checked: the caller keeps them in ``[0, E)``, as ``with_expert_bias`` states."""
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    monkeypatch.setattr(fused_glu, "_FusedExpertBiasGLU", _NoKernel())
    combine = GluCombine.gptoss(ALPHA, LIMIT)
    assert _REFUSED
    for case, (mutate, message) in _REFUSED.items():
        with subtests.test(case), pytest.raises(ValueError, match=message):
            combine.with_expert_bias(**_on_cuda(mutate(_operands())))


def test_without_the_fused_kernel_it_raises_rather_than_falling_back(monkeypatch):
    """CPU operands and ``HALO_FUSED_GLU=0`` keep the gathered add, which only the caller can run."""
    monkeypatch.setattr(fused_glu, "_FusedExpertBiasGLU", _NoKernel())
    combine = GluCombine.gptoss(ALPHA, LIMIT)
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    with pytest.raises(ValueError, match="not on CUDA"):
        combine.with_expert_bias(**_operands())
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    with pytest.raises(ValueError, match="HALO_FUSED_GLU=0"):
        combine.with_expert_bias(**_on_cuda(_operands()))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
