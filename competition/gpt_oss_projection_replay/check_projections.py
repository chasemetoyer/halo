"""Paired one-layer frozen projection replay screen through four PEFT LoRA modules."""

import functools
import statistics
import time

import torch
from peft import LoraConfig, inject_adapter_in_model
from torch import nn
from torch.utils.checkpoint import checkpoint

from halo.models.attention.gpt_oss_projection_replay import install_projection_replay
from halo.models.gradient_checkpointing import scoped_checkpoint_func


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
    originals = [m.forward for m in bases]
    for base in bases:
        install_projection_replay(base)
    replay = [m.forward for m in bases]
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
    assert all(m._halo_projection_counts == [1, 1] for m in bases) and len(stock) == 13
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
