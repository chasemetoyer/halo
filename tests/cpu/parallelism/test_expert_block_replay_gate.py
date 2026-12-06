#!/usr/bin/env python
"""Which gpt-oss expert blocks the reentrant checkpoint offers for whole-block replay: every frozen bf16 block with no
expert adapter on its projections, whatever the disable-adapters toggle reads, and none where an adapter runs. The
fused combine's CUDA requirement is lifted, so the decision is checked on CPU."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP

from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_module
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.models import TINY_GPTOSS_CONFIG

LAYERS, TOKENS = 24, 8
BLOCK_ATTRS = ("gate_proj_gmm", "up_proj_gmm", "down_proj")


@pytest.fixture
def lifted_cuda_requirement(monkeypatch):
    real = gpt_oss_module.find_expert_bias_refusal

    def on_any_device(gate_bias, up_bias, *, dtype, on_cuda):
        return real(gate_bias, up_bias, dtype=dtype, on_cuda=True)

    monkeypatch.setattr(gpt_oss_module, "find_expert_bias_refusal", on_any_device)


def _layer() -> EPGptOssMoELayer:
    torch.manual_seed(0)
    block = GptOssMLP(GptOssConfig(**TINY_GPTOSS_CONFIG))
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    return stubbed_rank_ep_layer(EPGptOssMoELayer, block.to(torch.bfloat16), 1, 1, 0, grouped=True).requires_grad_(
        False
    )


def _offered(layer: EPGptOssMoELayer) -> tuple[str, ...]:
    tokens = torch.zeros(TOKENS, layer.gate_proj_gmm.shape[1], dtype=torch.bfloat16)
    return layer._expert_block_replay_attrs(tokens, torch.bfloat16)


@pytest.mark.usefixtures("lifted_cuda_requirement")
def test_every_unadapted_layer_offers_its_block_with_adapters_switched_on():
    layers = [_layer() for _ in range(LAYERS)]
    assert all(layer._expert_adapters_enabled and not layer._expert_lora_attrs for layer in layers)
    assert sum(_offered(layer) == BLOCK_ATTRS for layer in layers) == LAYERS


@pytest.mark.usefixtures("lifted_cuda_requirement")
@pytest.mark.parametrize("adapted", BLOCK_ATTRS)
def test_an_adapted_projection_withholds_the_block_until_adapters_are_switched_off(adapted):
    layer = _layer()
    layer._expert_lora_attrs = frozenset({adapted})
    assert _offered(layer) == ()
    layer._expert_adapters_enabled = False
    assert _offered(layer) == BLOCK_ATTRS


@pytest.mark.usefixtures("lifted_cuda_requirement")
def test_a_bias_the_fused_combine_cannot_read_withholds_the_block():
    layer = _layer()
    layer.gate_proj_gmm_bias = nn.Parameter(layer.gate_proj_gmm_bias.data.float(), requires_grad=False)
    assert _offered(layer) == ()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
