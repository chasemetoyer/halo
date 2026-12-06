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


def _uses_bias_read(layer: EPGptOssMoELayer, tokens: torch.Tensor, **overrides) -> bool:
    biases = {"gate_bias": layer.gate_proj_gmm_bias, "up_bias": layer.up_proj_gmm_bias, **overrides}
    return layer._uses_fused_bias_glu(tokens, biases["gate_bias"], biases["up_bias"], torch.bfloat16)


def test_frozen_biases_in_the_compute_dtype_select_the_bias_read(monkeypatch):
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", True)
    layer = _frozen_layer()
    assert _uses_bias_read(layer, torch.zeros(ROWS, 4).as_subclass(CudaLike))


def test_everything_else_keeps_the_gathered_add(subtests, monkeypatch):
    """A trainable bias needs the gather's backward for its gradient; a bias in another dtype promotes the add, which the
    kernel's round to the compute dtype would not; CPU and the switch have no kernel to read it."""
    layer = _frozen_layer()
    cuda_tokens = torch.zeros(ROWS, 4).as_subclass(CudaLike)
    trainable = layer.up_proj_gmm_bias.detach().clone().requires_grad_(True)
    cases = {
        "trainable up bias": (cuda_tokens, {"up_bias": trainable}, True),
        "no gate bias": (cuda_tokens, {"gate_bias": None}, True),
        "fp32 gate bias (fp32_experts)": (cuda_tokens, {"gate_bias": layer.gate_proj_gmm_bias.float()}, True),
        "CPU tokens": (torch.zeros(ROWS, 4), {}, True),
        "HALO_FUSED_GLU=0": (cuda_tokens, {}, False),
    }
    assert cases
    for case, (tokens, overrides, fused_enabled) in cases.items():
        with subtests.test(case):
            monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", fused_enabled)
            assert not _uses_bias_read(layer, tokens, **overrides)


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
