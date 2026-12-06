#!/usr/bin/env python
"""GptOss's grouped expert FFN reads frozen gate and up biases inside the activation and keeps the gathered add
everywhere else: a trainable or missing bias, a bias in another dtype than the compute, CPU and ``HALO_FUSED_GLU=0``.
The kernel itself is ``tests/gpu/kernels/test_gpt_oss_expert_bias_glu.py``'s."""

import pytest
import torch

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.kernels import fused_glu
from halo.kernels.fused_glu import GluCombine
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
