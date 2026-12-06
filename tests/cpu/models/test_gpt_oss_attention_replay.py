"""Verify the captured backward uses recomputed inputs and CPU execution stays eager."""

import weakref

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from halo.models.attention.gpt_oss_attention_replay import (
    AttentionFrame,
    attention_replay_stats,
    install_full_attention_replay,
)


def test_checkpoint_replay_matches_two_output_attention():
    generator = torch.Generator().manual_seed(431)
    inputs = [torch.randn(rows, 8, generator=generator) for rows in (7, 5, 5)]

    def attention(q, k, v):
        scores = q @ k.T
        return scores.softmax(-1) @ v, scores.logsumexp(-1)

    def trial(use_replay):
        args = [x.detach().requires_grad_() for x in inputs]
        slots = []
        references = []

        def layer(*xs):
            if not use_replay:
                out, lse = attention(*xs)
            elif torch.is_grad_enabled():
                out, lse = slots.pop().replay(*xs)
            else:
                frame = AttentionFrame()
                slots.append(frame)
                references.append(weakref.ref(frame))
                out, lse = frame.capture(attention, *xs)
            return out * torch.sigmoid(lse[:, None] - 0.25)

        result = checkpoint(layer, *args, use_reentrant=True)
        result.sum().backward()
        assert all(ref() is None for ref in references)
        return result.detach(), *(x.grad for x in args)

    for stock, candidate in zip(trial(False), trial(True), strict=True):
        assert torch.equal(stock.contiguous().view(torch.uint8), candidate.contiguous().view(torch.uint8))


def test_unscoped_cpu_call_creates_no_frames(monkeypatch):
    module = torch.nn.Linear(8, 8)
    monkeypatch.setattr("halo.models.attention.gpt_oss_attention_replay.patch_flex_dispatch", lambda: None)
    x = torch.arange(8, dtype=torch.float32)
    stock = module(x)
    install_full_attention_replay(module)
    assert torch.equal(module(x), stock)
    assert attention_replay_stats(module)[""] == {"captured": 0, "replayed": 0, "bytes": 0}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
