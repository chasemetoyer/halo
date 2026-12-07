"""Reuse frozen PEFT base projections across the two passes of a reentrant checkpoint."""

import functools

import torch
from peft.tuners.lora.layer import Linear as LoraLinear
from torch import nn
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssAttention

from halo.models.gradient_checkpointing import active_recompute_scope


class ReplayedLinear(torch.autograd.Function):
    """Frozen Linear has only an input gradient, the output cotangent times the weight."""

    @staticmethod
    def forward(ctx, x, weight, kept):
        ctx.save_for_backward(weight)
        return kept

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        dx = torch.mm(grad.reshape(-1, weight.shape[0]), weight)
        return dx.reshape(*grad.shape[:-1], weight.shape[1]), None, None


def install_projection_replay(module, *, enabled=True):
    """Wrap an ordinary Linear instance once, preserving stock execution outside its checkpoint."""
    original = module.forward
    if hasattr(module, "_halo_projection_counts"):
        module._halo_projection_replay_enabled = enabled
        return
    if not enabled:
        return
    if getattr(original, "__func__", None) is not nn.Linear.forward:
        return
    module._halo_projection_counts = [0, 0]
    module._halo_projection_replay_enabled = True

    @functools.wraps(original)
    def forward(input):
        if not module._halo_projection_replay_enabled:
            return original(input)
        scope = active_recompute_scope()
        if (
            scope is None
            or not scope.grad_enabled
            or not module.training
            or not input.is_cuda
            or input.dtype != torch.bfloat16
            or module.weight.dtype != input.dtype
            or module.weight.requires_grad
            or (module.bias is not None and (module.bias.requires_grad or module.bias.dtype != input.dtype))
            or (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != input.dtype)
        ):
            return original(input)
        if scope.is_recompute:
            slot = scope.find_slot(module, "projection")
            if slot is None:
                return original(input)
            module._halo_projection_counts[1] += 1
            return ReplayedLinear.apply(input, module.weight, slot.pop("output"))
        if torch.is_grad_enabled():
            return original(input)
        output = original(input)
        scope.slot(module, "projection")["output"] = output
        module._halo_projection_counts[0] += 1
        return output

    module.forward = forward


def install_gpt_oss_projection_replay(model, *, enabled=True):
    """Select only stock Q/K/V/O base Linears wrapped by PEFT on GPT-OSS attention."""
    for attention in model.modules():
        if not isinstance(attention, GptOssAttention):
            continue
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            projection = getattr(attention, name)
            if isinstance(projection, LoraLinear) and type(projection.base_layer) is nn.Linear:
                install_projection_replay(projection.base_layer, enabled=enabled)
