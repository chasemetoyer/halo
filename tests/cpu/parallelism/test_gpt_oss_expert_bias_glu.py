#!/usr/bin/env python
"""GptOss's grouped expert FFN reads frozen gate and up biases inside the activation and keeps the gathered add
everywhere else: a trainable or missing bias, a bias in another dtype than the compute, CPU and ``HALO_FUSED_GLU=0``.
The kernel itself is ``tests/gpu/kernels/test_gpt_oss_expert_bias_glu.py``'s."""

import pytest
import torch

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.kernels import fused_glu, moe_permute
from halo.kernels.fused_glu import GluCombine
from halo.kernels.moe_permute import MoEWeightedUnpermute, build_inv_map
from tests.common.fake_cuda import CudaLike
from tests.common.grouped_gemm_layers import gemm_layer

ROWS = 24


def _frozen_layer() -> EPGptOssMoELayer:
    """One grouped-GEMM rank with every expert, frozen as the attention-LoRA recipe leaves it."""
    return gemm_layer("gpt_oss", "ep1", "defaults").requires_grad_(False)


class _StubKernel:
    def apply(self, *args):
        return None


def _with_expert_bias_refuses(layer: EPGptOssMoELayer, on_cuda: bool, gate_bias, up_bias) -> bool:
    """Whether ``with_expert_bias`` raises for these biases on bf16 projections, its kernel stubbed out."""
    width = layer.gate_proj_gmm_bias.shape[1]
    gate, up = (torch.zeros(ROWS, width, dtype=torch.bfloat16) for _ in range(2))
    if on_cuda:
        gate, up = gate.as_subclass(CudaLike), up.as_subclass(CudaLike)
    try:
        layer._gptoss_glu.with_expert_bias(gate, up, gate_bias, up_bias, torch.zeros(ROWS, dtype=torch.long))
    except ValueError:
        return True
    return False


def test_the_layer_gathers_the_biases_exactly_where_the_bias_read_refuses_them(subtests, monkeypatch):
    """One rule decides both, so the layer neither hands the kernel biases it refuses nor gathers biases it could read:
    frozen biases in the compute dtype are read; a trainable bias needs the gather's backward for its gradient, a bias in
    another dtype promotes the add, which the kernel's round to the compute dtype would not, and CPU and the switch
    have no kernel."""
    monkeypatch.setattr(fused_glu, "_FusedExpertBiasGLU", _StubKernel())
    layer = _frozen_layer()
    trainable = layer.up_proj_gmm_bias.detach().clone().requires_grad_(True)
    cases = {
        "frozen bf16 biases": (True, {}, True),
        "trainable up bias": (True, {"up_bias": trainable}, True),
        "no gate bias": (True, {"gate_bias": None}, True),
        "fp32 gate bias (fp32_experts)": (True, {"gate_bias": layer.gate_proj_gmm_bias.float()}, True),
        "CPU tokens": (False, {}, True),
        "HALO_FUSED_GLU=0": (True, {}, False),
    }
    assert cases
    reads = {}
    for case, (on_cuda, overrides, fused_enabled) in cases.items():
        with subtests.test(case):
            monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", fused_enabled)
            biases = {"gate_bias": layer.gate_proj_gmm_bias, "up_bias": layer.up_proj_gmm_bias, **overrides}
            tokens = torch.zeros(ROWS, 4).as_subclass(CudaLike) if on_cuda else torch.zeros(ROWS, 4)
            reads[case] = layer._uses_fused_bias_glu(tokens, biases["gate_bias"], biases["up_bias"], torch.bfloat16)
            assert reads[case] != _with_expert_bias_refuses(layer, on_cuda, biases["gate_bias"], biases["up_bias"])
    assert reads == {case: case == "frozen bf16 biases" for case in cases}, reads


def _sorted_receive(layer: EPGptOssMoELayer) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    tokens = torch.randn(ROWS, layer.hidden_dim, generator=generator).to(torch.bfloat16)
    # Distinct experts per token, as a top-k picks them.
    experts = torch.rand(ROWS, layer.experts_per_rank, generator=generator).argsort(dim=1)[:, : layer.top_k]
    weights = torch.full((ROWS, layer.top_k), 1.0 / layer.top_k)
    sorted_tokens, offs, _, _, sorted_expert_ids, _ = layer._sort_tokens_for_grouped_mm(
        tokens, experts, weights, recv_counts=None
    )
    return sorted_tokens, offs, sorted_expert_ids


def test_the_bias_read_gets_each_table_with_its_half_and_keeps_the_down_projection(monkeypatch):
    """With the read standing in as the gathered add it replaces, the FFN must return the gathered path's output to the
    bit: a swapped table, the wrong ids or a dropped down bias would each change it."""
    layer = _frozen_layer()
    sorted_tokens, offs, sorted_expert_ids = _sorted_receive(layer)
    gathered = layer._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, torch.bfloat16)

    seen = []

    def read_in_kernel(combine, gate, up, gate_bias, up_bias, expert_ids):
        seen.append((gate_bias, up_bias, expert_ids))
        return combine(gate + gate_bias[expert_ids], up + up_bias[expert_ids])

    monkeypatch.setattr(GluCombine, "with_expert_bias", read_in_kernel)
    monkeypatch.setattr(EPGptOssMoELayer, "_uses_fused_bias_glu", lambda *args: True)
    read = layer._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, torch.bfloat16)

    assert len(seen) == 1
    gate_bias, up_bias, expert_ids = seen[0]
    assert gate_bias is layer.gate_proj_gmm_bias and up_bias is layer.up_proj_gmm_bias
    assert expert_ids is sorted_expert_ids
    assert torch.equal(read, gathered)


def _unpermute_bias_refuses(layer: EPGptOssMoELayer, on_cuda: bool, down_bias) -> bool:
    expert_out = torch.zeros(ROWS, layer.hidden_dim, dtype=torch.bfloat16)
    weights = torch.ones(ROWS, dtype=torch.bfloat16)
    token_idx = torch.arange(ROWS, dtype=torch.long)
    inv_map = build_inv_map(token_idx, ROWS, 1)
    expert_ids = torch.zeros(ROWS, dtype=torch.long)
    if on_cuda:
        expert_out = expert_out.as_subclass(CudaLike)
    try:
        MoEWeightedUnpermute.apply(expert_out, weights, token_idx, inv_map, down_bias, expert_ids)
    except ValueError:
        return True
    return False


def test_the_layer_defers_down_bias_exactly_where_unpermute_accepts_it(subtests, monkeypatch):
    """One refusal rule governs ``EPGptOssMoELayer._uses_fused_unpermute_bias`` and ``MoEWeightedUnpermute``."""
    monkeypatch.setattr(moe_permute, "gather_reduce_rows", lambda src, *args, **kwargs: src)
    layer = _frozen_layer()
    trainable = layer.down_proj_bias.detach().clone().requires_grad_(True)
    cases = {
        "frozen bf16 bias": (True, layer.down_proj_bias),
        "trainable down bias": (True, trainable),
        "no down bias": (True, None),
        "fp32 down bias (fp32_experts)": (True, layer.down_proj_bias.float()),
        "CPU tokens": (False, layer.down_proj_bias),
    }
    reads = {}
    for case, (on_cuda, down_bias) in cases.items():
        with subtests.test(case):
            tokens = torch.zeros(ROWS, 4).as_subclass(CudaLike) if on_cuda else torch.zeros(ROWS, 4)
            reads[case] = layer._uses_fused_unpermute_bias(tokens, down_bias, torch.bfloat16)
            assert reads[case] != _unpermute_bias_refuses(layer, on_cuda, down_bias)
    assert reads == {case: case == "frozen bf16 bias" for case in cases}, reads


def test_unpermute_bias_validation_rejects_malformed_operands(subtests):
    expert_out = torch.zeros(ROWS, 8, dtype=torch.bfloat16).as_subclass(CudaLike)
    weights = torch.ones(ROWS, dtype=torch.bfloat16)
    token_idx = torch.arange(ROWS, dtype=torch.long)
    inv_map = build_inv_map(token_idx, ROWS, 1)
    bias = torch.zeros(4, 8, dtype=torch.bfloat16)
    expert_ids = torch.zeros(ROWS, dtype=torch.long)
    bad = {
        "bias without expert_ids": (expert_out, bias, None, "together"),
        "expert_ids without bias": (expert_out, None, expert_ids, "together"),
        "wrong bias width": (expert_out, bias[:, :-1], expert_ids, r"\[experts, 8\] table"),
        "int32 expert_ids": (expert_out, bias, expert_ids.int(), "int64"),
        "wrong expert_ids length": (expert_out, bias, expert_ids[:-1], "one int64 id per row"),
    }
    for name, (eo, b, eids, msg) in bad.items():
        with subtests.test(name), pytest.raises(ValueError, match=msg):
            MoEWeightedUnpermute.apply(eo, weights, token_idx, inv_map, b, eids)


def test_deferred_down_bias_matches_gathered_ffn_output(monkeypatch):
    """Deferring ``down_proj_bias`` leaves only the bias add out of ``_grouped_expert_ffn_without_down_bias``."""
    layer = _frozen_layer()
    sorted_tokens, offs, sorted_expert_ids = _sorted_receive(layer)
    gathered = layer._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, torch.bfloat16)

    monkeypatch.setattr(EPGptOssMoELayer, "_uses_fused_unpermute_bias", lambda *args: True)
    raw_down, deferred_bias = layer._grouped_expert_ffn_for_unpermute(
        sorted_tokens, offs, sorted_expert_ids, torch.bfloat16
    )
    assert deferred_bias is layer.down_proj_bias
    assert torch.equal(raw_down + deferred_bias[sorted_expert_ids], gathered)


@pytest.mark.parametrize("extra_args", ((), (None, None)), ids=("4-arg", "6-arg"))
@pytest.mark.parametrize("weight_grad", (False, True), ids=("frozen-weights", "grad-weights"))
def test_unpermute_backward_matches_forward_arity(extra_args, weight_grad):
    token_idx = torch.arange(ROWS, dtype=torch.long)
    inv_map = build_inv_map(token_idx, ROWS, 1)
    eo = torch.randn(ROWS, 8, dtype=torch.float64, requires_grad=True)
    w = torch.rand(ROWS, dtype=torch.float64, requires_grad=weight_grad)
    out = MoEWeightedUnpermute.apply(eo, w, token_idx, inv_map, *extra_args)
    out.sum().backward()
    assert eo.grad is not None
    assert (w.grad is not None) == weight_grad


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
