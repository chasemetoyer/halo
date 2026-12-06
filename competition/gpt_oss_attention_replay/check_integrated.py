"""Exercise full-attention module dispatch and checkpoint frames with real GPT-OSS projections."""

from functools import partial
from unittest.mock import patch

import torch
from torch.nn.attention.flex_attention import create_block_mask
from torch.utils.checkpoint import checkpoint
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssAttention, GptOssConfig

from halo.models.attention.gpt_oss_attention_replay import AttentionFrame, install_full_attention_replay
from halo.models.gradient_checkpointing import scoped_checkpoint_func


def check(tokens):
    torch.manual_seed(89)
    config = GptOssConfig()
    config._attn_implementation = "flex_attention"
    module = (
        GptOssAttention(config, config.layer_types.index("full_attention")).cuda().bfloat16().requires_grad_(False)
    )
    module.sinks.copy_(torch.linspace(-1, 1, config.num_attention_heads))
    inputs = torch.randn(1, tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    angle = torch.randn(1, tokens, module.head_dim // 2, device="cuda")
    rotary = angle.cos().bfloat16(), angle.sin().bfloat16()
    mask = create_block_mask(lambda b, h, q, k: q >= k, 1, 1, tokens, tokens, device="cuda")
    dy = torch.randn_like(inputs)
    scoped = scoped_checkpoint_func(partial(checkpoint, use_reentrant=True))

    def trial():
        x = inputs.detach().requires_grad_()
        out = scoped(lambda hidden: module(hidden, position_embeddings=rotary, attention_mask=mask)[0], x)
        out.backward(dy)
        return out.detach(), x.grad

    stock = trial()
    install_full_attention_replay(module)
    with (
        patch.object(AttentionFrame, "capture", autospec=True, side_effect=AttentionFrame.capture) as capture,
        patch.object(AttentionFrame, "replay", autospec=True, side_effect=AttentionFrame.replay) as replay,
    ):
        candidate = trial()
        assert (capture.call_count, replay.call_count) == (1, 1)
    retained = module._halo_attention_replay_bytes
    output_bytes = tokens * config.num_attention_heads * module.head_dim * 2
    two_aux_bytes = tokens * config.num_attention_heads * 2 * 4
    # Allow up to one MiB of shared block-mask metadata in this single-layer inventory.
    assert output_bytes <= retained <= output_bytes + two_aux_bytes + 2**20, retained
    for a, b in zip(stock, candidate, strict=True):
        assert torch.isfinite(a).all() and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    print(tokens, "integrated output/d_hidden byte parity, capture/replay 1/1; retained bytes", retained)  # noqa: T201


if __name__ == "__main__":
    for length in (2048, 8192):
        check(length)
