"""Check projection replay through GPT-OSS sink attention with nonzero, trainable PEFT adapters."""

from functools import partial

import torch
from peft import LoraConfig, inject_adapter_in_model
from torch.nn.attention.flex_attention import create_block_mask
from torch.utils.checkpoint import checkpoint
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssAttention, GptOssConfig

from halo.models.attention.gpt_oss_projection_replay import install_gpt_oss_projection_replay
from halo.models.gradient_checkpointing import scoped_checkpoint_func


def check(tokens):
    torch.manual_seed(89)
    config = GptOssConfig()
    config._attn_implementation = "flex_attention"
    module = (
        GptOssAttention(config, config.layer_types.index("full_attention")).cuda().bfloat16().requires_grad_(False)
    )
    module.sinks.copy_(torch.linspace(-1, 1, config.num_attention_heads))
    names = ("q_proj", "k_proj", "v_proj", "o_proj")
    inject_adapter_in_model(
        LoraConfig(r=64, lora_alpha=128, init_lora_weights=False, target_modules=list(names)), module
    )
    module.bfloat16()
    inputs = torch.randn(1, tokens, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    angle = torch.randn(1, tokens, module.head_dim // 2, device="cuda")
    rotary = angle.cos().bfloat16(), angle.sin().bfloat16()
    mask = create_block_mask(lambda b, h, q, k: q >= k, 1, 1, tokens, tokens, device="cuda")
    dy = torch.randn_like(inputs)
    scoped = scoped_checkpoint_func(partial(checkpoint, use_reentrant=True))

    def trial():
        module.zero_grad(set_to_none=True)
        x = inputs.detach().requires_grad_()
        out = scoped(lambda hidden: module(hidden, position_embeddings=rotary, attention_mask=mask)[0], x)
        out.backward(dy)
        return [out.detach(), x.grad, *(p.grad for p in module.parameters() if p.requires_grad)]

    stock = trial()
    install_gpt_oss_projection_replay(module)
    candidate = trial()
    counts = [getattr(module, name).base_layer._halo_projection_counts for name in names]
    assert counts == [[1, 1]] * 4 and len(stock) == 10
    for a, b in zip(stock, candidate, strict=True):
        assert torch.isfinite(a).all() and a.count_nonzero() > 0
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    print(  # noqa: T201
        tokens,
        "byte-identical sink output, d_hidden and eight adapter gradients; captures/replays",
        counts,
        flush=True,
    )


if __name__ == "__main__":
    for length in (2048, 8192):
        check(length)
