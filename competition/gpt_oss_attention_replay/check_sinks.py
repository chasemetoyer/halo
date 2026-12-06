"""Single full-attention layer check using the installed Transformers sink implementation."""

import statistics
import time
from contextlib import nullcontext
from unittest.mock import patch

import torch
from torch.nn.attention.flex_attention import AuxOutput, create_block_mask
from torch.utils.checkpoint import checkpoint
from transformers.integrations import flex_attention as hf_flex

from halo.models.attention.gpt_oss_attention_replay import AttentionFrame


def check(tokens):
    torch.manual_seed(73)
    device = torch.device("cuda")
    module = torch.nn.Module().train()
    inputs = [
        torch.randn(1, tokens, heads, 64, device=device, dtype=torch.bfloat16).transpose(1, 2) for heads in (64, 8, 8)
    ]
    sinks = torch.linspace(-1, 1, 64, device=device, dtype=torch.bfloat16)
    mask = create_block_mask(lambda b, h, q, k: q >= k, 1, 1, tokens, tokens, device=device)
    cotangent = torch.randn_like(inputs[0].transpose(1, 2))
    frame = AttentionFrame()
    original = hf_flex.compile_friendly_flex_attention

    def hooked(q, k, v, **kwargs):
        def attention(*args):
            out, aux = original(*args, **kwargs)
            return out, aux.lse

        if torch.is_grad_enabled():
            out, lse = frame.replay(q, k, v)
        else:
            out, lse = frame.capture(attention, q, k, v)
        return out, AuxOutput(lse=lse)

    def layer(q, k, v):
        return hf_flex.flex_attention_forward(module, q, k, v, mask, scaling=0.125, s_aux=sinks)[0]

    def trial():
        args = [x.detach().requires_grad_() for x in inputs]
        out = checkpoint(layer, *args, use_reentrant=True)
        out.backward(cotangent)
        return (out.detach(), *(arg.grad for arg in args))

    stock = trial()
    with patch.object(hf_flex, "compile_friendly_flex_attention", hooked):
        candidate = trial()
    for name, a, b in zip(("output", "dq", "dk", "dv"), stock, candidate, strict=True):
        if not torch.isfinite(a).all() or not torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        ):
            raise AssertionError(f"{tokens}: {name} failed finite byte parity")
    print(  # noqa: T201 - standalone GPU check result
        tokens,
        "byte parity passed; retained storage bytes including shared masks:",
        sum(frame.retained_storages.values()),
    )

    samples = []
    for block in range(14):
        times = {}
        for candidate_arm in (False, True) if block % 2 == 0 else (True, False):
            context = (
                patch.object(hf_flex, "compile_friendly_flex_attention", hooked) if candidate_arm else nullcontext()
            )
            with context:
                torch.cuda.synchronize()
                start = time.perf_counter()
                trial()
                torch.cuda.synchronize()
                times[candidate_arm] = (time.perf_counter() - start) * 1000
        if block >= 2:
            samples.append(12 * (times[False] - times[True]))
    print(  # noqa: T201
        tokens, "projected 12-layer paired differences ms", samples, "median", statistics.median(samples), flush=True
    )


if __name__ == "__main__":
    for seq in (2048, 8192):
        check(seq)
