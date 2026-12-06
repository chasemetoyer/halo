"""Paired one-layer frozen projection replay screen through four PEFT LoRA modules."""

import functools
import statistics
import time

import torch
from peft import LoraConfig, inject_adapter_in_model
from torch import nn
from torch.utils.checkpoint import checkpoint

from halo.models.gradient_checkpointing import active_recompute_scope, scoped_checkpoint_func


class ReplayedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, kept):
        ctx.save_for_backward(weight)
        return kept

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        dx = torch.mm(grad.reshape(-1, weight.shape[0]), weight)
        return dx.reshape(*grad.shape[:-1], weight.shape[1]), None, None


def install_replay(module, counts):
    original = module.forward

    @functools.wraps(original)
    def forward(x):
        scope = active_recompute_scope()
        if (
            scope is None
            or not scope.grad_enabled
            or not module.training
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or module.weight.dtype != x.dtype
            or module.weight.requires_grad
            or (module.bias is not None and module.bias.requires_grad)
        ):
            return original(x)
        if scope.is_recompute:
            slot = scope.find_slot(module, "projection")
            if slot is None:
                return original(x)
            counts[1] += 1
            return ReplayedLinear.apply(x, module.weight, slot.pop("output"))
        if torch.is_grad_enabled():
            return original(x)
        output = original(x)
        scope.slot(module, "projection")["output"] = output
        counts[0] += 1
        return output

    return forward


def check(tokens):
    torch.manual_seed(63)
    holder = nn.Module()
    shapes = {"q_proj": (2880, 4096), "k_proj": (2880, 512), "v_proj": (2880, 512), "o_proj": (4096, 2880)}
    for name, dims in shapes.items():
        setattr(holder, name, nn.Linear(*dims, device="cuda", dtype=torch.bfloat16).requires_grad_(False))
    inject_adapter_in_model(
        LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, init_lora_weights=False, target_modules=list(shapes)),
        holder,
    )
    holder.bfloat16()
    bases = [getattr(holder, name).base_layer for name in shapes]
    counts = [0, 0]
    originals = [m.forward for m in bases]
    replay = [install_replay(m, counts) for m in bases]
    x0 = torch.randn(1, tokens, 2880, device="cuda", dtype=torch.bfloat16)
    cotangents = [torch.randn(1, tokens, w, device="cuda", dtype=torch.bfloat16) for w in (4096, 2880, 512, 512)]
    scoped = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))

    def projections(x):
        q = holder.q_proj(x)
        return q, holder.o_proj(q), holder.k_proj(x), holder.v_proj(x)

    def step(candidate):
        for module, fn in zip(bases, replay if candidate else originals, strict=True):
            module.forward = fn
        holder.zero_grad(set_to_none=True)
        x = x0.detach().requires_grad_()
        outputs = scoped(projections, x)
        torch.autograd.backward(outputs, cotangents)
        return [*outputs, x.grad, *(p.grad for p in holder.parameters() if p.requires_grad)]

    stock = [t.detach().clone() for t in step(False)]
    candidate = step(True)
    assert counts == [4, 4] and len(stock) == 13
    for a, b in zip(stock, candidate, strict=True):
        assert torch.isfinite(a).all() and a.count_nonzero() > 0
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    del stock, candidate
    differences = []
    for block in range(14):
        durations = {}
        for arm in (False, True) if block % 2 == 0 else (True, False):
            torch.cuda.synchronize()
            start = time.perf_counter()
            step(arm)
            torch.cuda.synchronize()
            durations[arm] = time.perf_counter() - start
        if block >= 2:
            differences.append(24000 * (durations[False] - durations[True]))
    print(  # noqa: T201
        tokens,
        "byte parity passed; 24-layer projected savings ms",
        differences,
        "median",
        statistics.median(differences),
        flush=True,
    )


if __name__ == "__main__":
    for length in (2048, 8192):
        check(length)
