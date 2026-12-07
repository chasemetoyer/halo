"""Projection replay preserves the frozen Linear dgrad and selects only adapter-wrapped attention."""

import pytest
import torch
from peft import LoraConfig, inject_adapter_in_model
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssAttention, GptOssConfig

from halo.models.attention.gpt_oss_projection_replay import ReplayedLinear, install_gpt_oss_projection_replay


def test_linear_dgrad_matches_stock_with_strided_cotangent():
    layer = torch.nn.Linear(7, 5).requires_grad_(False)
    x = torch.randn(2, 3, 7, requires_grad=True)
    grad = torch.randn(2, 5, 3).transpose(1, 2)
    out = layer(x)
    replay = ReplayedLinear.apply(x, layer.weight, out.detach())
    dx = torch.autograd.grad(out, x, grad)[0]
    replay_dx = torch.autograd.grad(replay, x, grad)[0]
    assert torch.equal(replay.view(torch.uint8), out.view(torch.uint8))
    assert torch.equal(replay_dx.view(torch.uint8), dx.view(torch.uint8))


def test_install_selects_only_base_layers_and_is_idempotent():
    with torch.device("meta"):
        attn = GptOssAttention(GptOssConfig(), 0)
        inject_adapter_in_model(LoraConfig(r=2, target_modules=["q_proj", "o_proj"]), attn)
    install_gpt_oss_projection_replay(attn)
    forward = attn.q_proj.base_layer.forward
    install_gpt_oss_projection_replay(attn)
    assert attn.q_proj.base_layer.forward is forward
    assert attn.o_proj.base_layer._halo_projection_counts == [0, 0]
    assert not hasattr(attn.k_proj, "_halo_projection_counts")
    assert not hasattr(attn.q_proj.lora_A["default"], "_halo_projection_counts")
    install_gpt_oss_projection_replay(attn, enabled=False)
    assert not attn.q_proj.base_layer._halo_projection_replay_enabled
    install_gpt_oss_projection_replay(attn)
    assert attn.q_proj.base_layer._halo_projection_replay_enabled
    assert attn.q_proj.base_layer.forward is forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
