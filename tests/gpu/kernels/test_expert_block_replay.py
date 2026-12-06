#!/usr/bin/env python
"""The reentrant checkpoint's expert-block replay on gpt-oss: the recompute attaches the first pass's sort, base
products and unpermuted output, runs no sort, combine or unpermute kernel, and every gradient matches the stock
recompute and the GEMM-only replay bit for bit; a block kept in part falls back to the GEMM replay."""

import contextlib
import functools
from unittest.mock import patch

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile
from torch.utils.checkpoint import checkpoint
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.moe_layer import compute
from halo.distributed.expert_parallel.moe_layer.compute import expert_block_replay_counts, gemm_replay_counts
from halo.env import env_pinned
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.rank_log import log

LAYERS, TOKENS, HIDDEN, INTERMEDIATE, EXPERTS, TOP_K = 3, 1024, 512, 384, 8, 4
REPLAY_KNOB = "HALO_MOE_GEMM_REPLAY_MEMORY_FRACTION"
# Kernels only the expert block's forward launches: the sort, the fused combine and the unpermute's gather-reduce
# (which the permute's backward also launches, once per layer).
_BLOCK_FORWARD_KERNELS = ("_histogram_kernel", "_place_kernel", "_glu_fwd_kernel", "_gather_reduce_kernel")


def _layer() -> EPGptOssMoELayer:
    """A one-rank grouped-GEMM layer holding every expert, frozen as the attention-LoRA recipe leaves it."""
    config = GptOssConfig(
        **{
            **TINY_GPTOSS_CONFIG,
            "hidden_size": HIDDEN,
            "intermediate_size": INTERMEDIATE,
            "num_local_experts": EXPERTS,
            "num_experts_per_tok": TOP_K,
        }
    )
    torch.manual_seed(0)
    with torch.device("cuda"):
        block = GptOssMLP(config)
    for name, parameter in block.named_parameters():
        nn.init.normal_(parameter, std=0.5 if name.endswith("_bias") else 0.02)
    return stubbed_rank_ep_layer(EPGptOssMoELayer, block.to(torch.bfloat16), 1, 1, 0, grouped=True).requires_grad_(
        False
    )


class _Block(nn.Module):
    """A trainable projection and router (the attention LoRA's and the gate's stand-ins) feeding the frozen expert
    compute, whose routing weights carry the router's gradient back to the hidden states."""

    def __init__(self, experts: EPGptOssMoELayer):
        super().__init__()
        self.proj = nn.Linear(HIDDEN, HIDDEN, device="cuda", dtype=torch.bfloat16)
        self.router = nn.Linear(HIDDEN, EXPERTS, device="cuda", dtype=torch.bfloat16)
        self.experts = experts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        logits, chosen = torch.topk(self.router(h).float(), TOP_K, dim=-1)
        return x + self.experts._compute_experts(
            h, chosen, torch.softmax(logits, dim=-1), torch.bfloat16, recv_counts=None
        )


def _train_step(experts: EPGptOssMoELayer, fraction: str, *, reentrant: bool = True, kernels: bool = False):
    """``(gradients, counter deltas, backward kernel counts)`` of one checkpointed step over ``LAYERS`` blocks."""
    torch.manual_seed(1)
    blocks = [_Block(experts) for _ in range(LAYERS)]
    x = torch.randn(TOKENS, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    run = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=reentrant))
    before = gemm_replay_counts(), expert_block_replay_counts()
    with env_pinned(REPLAY_KNOB, fraction):
        hidden = x
        for block in blocks:
            hidden = run(block, hidden)
        loss = hidden.float().square().sum()
        with profile(activities=[ProfilerActivity.CUDA]) if kernels else contextlib.nullcontext() as prof:
            loss.backward()
            torch.cuda.synchronize()
    after = gemm_replay_counts(), expert_block_replay_counts()
    deltas = {
        f"{kind}_{key}": now[key] - then[key]
        for kind, now, then in (("gemm", after[0], before[0]), ("block", after[1], before[1]))
        for key in now
    }
    grads = {"x": x.grad}
    for index, block in enumerate(blocks):
        grads |= {f"{index}.{name}": p.grad for name, p in block.named_parameters() if p.requires_grad}
    launched = {}
    if kernels:
        names = [event.name for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA]
        launched = {kernel: sum(kernel in name for name in names) for kernel in _BLOCK_FORWARD_KERNELS}
    return grads, deltas, launched


def _assert_bitwise(grads: dict, reference: dict, label: str) -> None:
    assert grads.keys() == reference.keys(), (label, grads.keys(), reference.keys())
    for name, grad in grads.items():
        want = reference[name]
        same = grad.view(torch.uint8).equal(want.view(torch.uint8))
        assert same, f"{label}: {name} differs from the stock recompute ({int((grad != want).sum())} elements)"


def _block_only_off():
    return patch.object(EPGptOssMoELayer, "_expert_block_replay_attrs", return_value=())


def test_the_block_replay_is_bitwise_and_runs_no_block_kernel(experts):
    stock, stock_counts, stock_kernels = _train_step(experts, "0", kernels=True)
    with _block_only_off():
        gemm_only, gemm_counts, _ = _train_step(experts, "0.5")
    replay, counts, kernels = _train_step(experts, "0.5", kernels=True)
    log(f"  stock bwd kernels {stock_kernels}; block replay bwd kernels {kernels}; counts {counts}")
    assert stock_counts == dict.fromkeys(stock_counts, 0), stock_counts
    assert gemm_counts == {"gemm_kept": 3 * LAYERS, "gemm_replayed": 3 * LAYERS, "block_kept": 0, "block_replayed": 0}
    assert counts == {
        "gemm_kept": 3 * LAYERS,
        "gemm_replayed": 3 * LAYERS,
        "block_kept": LAYERS,
        "block_replayed": LAYERS,
    }, counts
    assert {k: stock_kernels[k] for k in _BLOCK_FORWARD_KERNELS[:3]} == dict.fromkeys(
        _BLOCK_FORWARD_KERNELS[:3], LAYERS
    )
    assert {k: kernels[k] for k in _BLOCK_FORWARD_KERNELS[:3]} == dict.fromkeys(_BLOCK_FORWARD_KERNELS[:3], 0), kernels
    assert kernels["_gather_reduce_kernel"] == stock_kernels["_gather_reduce_kernel"] - LAYERS, (
        kernels,
        stock_kernels,
    )
    _assert_bitwise(gemm_only, stock, "gemm-only replay")
    _assert_bitwise(replay, stock, "block replay")


def test_a_block_whose_output_misses_the_budget_replays_its_gemms_only(experts):
    stock, _, _ = _train_step(experts, "0")
    fits = compute._fits_gemm_replay_budget

    def refuse_block_output(output, fraction):
        return output.shape[0] != TOKENS and fits(output, fraction)

    with patch.object(compute, "_fits_gemm_replay_budget", side_effect=refuse_block_output):
        grads, counts, _ = _train_step(experts, "0.5")
    assert counts == {"gemm_kept": 3 * LAYERS, "gemm_replayed": 3 * LAYERS, "block_kept": 0, "block_replayed": 0}
    _assert_bitwise(grads, stock, "block output past budget")


def test_a_block_missing_one_base_product_is_not_kept(experts):
    stock, _, _ = _train_step(experts, "0")
    fits = compute._fits_gemm_replay_budget

    def refuse_down_product(output, fraction):
        is_down = output.shape == (TOKENS * TOP_K, HIDDEN)
        return not is_down and fits(output, fraction)

    with patch.object(compute, "_fits_gemm_replay_budget", side_effect=refuse_down_product):
        grads, counts, _ = _train_step(experts, "0.5")
    assert counts == {"gemm_kept": 2 * LAYERS, "gemm_replayed": 2 * LAYERS, "block_kept": 0, "block_replayed": 0}
    _assert_bitwise(grads, stock, "down product past budget")


def test_past_the_memory_budget_nothing_replays(experts):
    stock, _, _ = _train_step(experts, "0")
    grads, counts, _ = _train_step(experts, "0.000001")
    assert counts == dict.fromkeys(counts, 0), counts
    _assert_bitwise(grads, stock, "budget 1e-6")


def test_a_non_reentrant_checkpoint_keeps_nothing(experts):
    stock, _, _ = _train_step(experts, "0", reentrant=False)
    grads, counts, _ = _train_step(experts, "0.5", reentrant=False)
    assert counts == dict.fromkeys(counts, 0), counts
    _assert_bitwise(grads, stock, "non-reentrant")


def test_an_adapted_projection_keeps_its_block_off_the_replay(experts):
    tokens = torch.zeros(TOKENS, HIDDEN, device="cuda", dtype=torch.bfloat16)
    assert experts._expert_block_replay_attrs(tokens, torch.bfloat16) == ("gate_proj_gmm", "up_proj_gmm", "down_proj")
    with patch.object(experts, "_expert_lora_attrs", frozenset({"down_proj"})):
        assert experts._expert_block_replay_attrs(tokens, torch.bfloat16) == ()
        with patch.object(experts, "_expert_adapters_enabled", False):
            assert experts._expert_block_replay_attrs(tokens, torch.bfloat16) != ()


@gpu_test_main(exact_world_size=1, prefix="expert_block_replay", partial_state=False)
def run(ctx) -> dict:
    log(f"Expert-block replay tests on {torch.cuda.get_device_name()}")
    experts = _layer()
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "block_replay_bitwise_no_block_kernel",
        functools.partial(test_the_block_replay_is_bitwise_and_runs_no_block_kernel, experts),
    )
    record_check(
        checks,
        "block_output_past_budget_replays_gemms_only",
        functools.partial(test_a_block_whose_output_misses_the_budget_replays_its_gemms_only, experts),
    )
    record_check(
        checks,
        "block_missing_a_product_not_kept",
        functools.partial(test_a_block_missing_one_base_product_is_not_kept, experts),
    )
    record_check(
        checks, "past_budget_nothing_replays", functools.partial(test_past_the_memory_budget_nothing_replays, experts)
    )
    record_check(
        checks,
        "non_reentrant_keeps_nothing",
        functools.partial(test_a_non_reentrant_checkpoint_keeps_nothing, experts),
    )
    record_check(
        checks,
        "adapted_projection_not_replayed",
        functools.partial(test_an_adapted_projection_keeps_its_block_off_the_replay, experts),
    )
    return {"checks": checks}


if __name__ == "__main__":
    raise SystemExit(run())
