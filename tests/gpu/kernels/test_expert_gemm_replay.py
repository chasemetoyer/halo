#!/usr/bin/env python
"""The reentrant checkpoint's expert GEMM replay: the recompute attaches the first pass's frozen base product instead of
running the GEMM, and every gradient matches the stock recompute bit for bit; past the memory budget it recomputes."""

import contextlib
import functools
import os

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer.compute import EPExpertComputeMixin, gemm_replay_counts
from halo.env import env_pinned
from halo.kernels.grouped_mm import grouped_mm
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
LAYERS, EXPERTS, HIDDEN, WIDTH = 3, 4, 128, 256
COUNTS = (40, 0, 77, 139)
REPLAY_KNOB = "HALO_MOE_GEMM_REPLAY_MEMORY_FRACTION"


class _ExpertLayer(nn.Module):
    """A trainable input projection (the attention LoRA's stand-in) feeding two frozen grouped-GEMM projections through
    the mixin's base projection."""

    _lowp = None
    _expert_base_proj = EPExpertComputeMixin._expert_base_proj

    def __init__(self, gemm_calls: list[str]):
        super().__init__()
        self.inp = nn.Linear(HIDDEN, HIDDEN, device=DEV, dtype=torch.bfloat16)
        self.up = nn.Parameter(torch.randn(EXPERTS, HIDDEN, WIDTH, device=DEV, dtype=torch.bfloat16) / 16, False)
        self.down = nn.Parameter(torch.randn(EXPERTS, WIDTH, HIDDEN, device=DEV, dtype=torch.bfloat16) / 16, False)
        self.gemm_calls = gemm_calls

    def _grouped_mm(self, mat_a, mat_b, *, offs=None, lowp=True):
        self.gemm_calls.append("grad" if torch.is_grad_enabled() else "no_grad")
        return grouped_mm(mat_a, mat_b, offs=offs)

    def forward(self, x, offs):
        hidden = torch.nn.functional.gelu(self._expert_base_proj(self.inp(x), "up", offs, torch.bfloat16))
        return x + self._expert_base_proj(hidden, "down", offs, torch.bfloat16)


@contextlib.contextmanager
def _replay_knob(fraction: str | None):
    """The knob pinned to ``fraction``, or unset for the default."""
    if fraction is not None:
        with env_pinned(REPLAY_KNOB, fraction):
            yield
        return
    previous = os.environ.pop(REPLAY_KNOB, None)
    try:
        yield
    finally:
        if previous is not None:
            os.environ[REPLAY_KNOB] = previous


def _train_step(fraction: str | None, expert_dtype=torch.bfloat16, trainable_experts=False):
    """The step's base GEMM calls by grad mode and its gradients; ``fraction`` None leaves the knob unset."""
    torch.manual_seed(0)
    calls: list[str] = []
    layers = [_ExpertLayer(calls) for _ in range(LAYERS)]
    for layer in layers:
        for name in ("up", "down"):
            weight = getattr(layer, name)
            setattr(layer, name, nn.Parameter(weight.data.to(expert_dtype), trainable_experts))
    x = torch.randn(sum(COUNTS), HIDDEN, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.cumsum(torch.tensor(COUNTS, device=DEV), 0).to(torch.int32)
    run = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=True))
    with _replay_knob(fraction):
        hidden = x
        for layer in layers:
            hidden = run(layer, hidden, offs)
        hidden.float().square().sum().backward()
    grads = {"x": x.grad}
    for index, layer in enumerate(layers):
        grads |= {f"{index}.{name}": param.grad for name, param in layer.named_parameters() if param.requires_grad}
    return calls, grads


def _assert_bitwise(grads, reference):
    assert grads.keys() == reference.keys()
    for name, grad in grads.items():
        assert torch.equal(grad, reference[name]), f"{name} differs from the stock recompute"


def test_the_recompute_replays_every_base_gemm_bitwise():
    stock_calls, stock = _train_step("0")
    before = gemm_replay_counts()
    calls, grads = _train_step("0.5")
    after = gemm_replay_counts()
    assert {key: after[key] - before[key] for key in after} == {"kept": 2 * LAYERS, "replayed": 2 * LAYERS}
    assert stock_calls == ["no_grad", "no_grad"] * LAYERS + ["grad", "grad"] * LAYERS, stock_calls
    assert calls == ["no_grad", "no_grad"] * LAYERS, f"the recompute still ran base GEMMs: {calls}"
    _assert_bitwise(grads, stock)


def test_the_default_replays_and_zero_turns_it_off():
    stock_calls, stock = _train_step("0")
    assert stock_calls == ["no_grad", "no_grad"] * LAYERS + ["grad", "grad"] * LAYERS, stock_calls
    before = gemm_replay_counts()
    calls, grads = _train_step(None)
    after = gemm_replay_counts()
    assert {key: after[key] - before[key] for key in after} == {"kept": 2 * LAYERS, "replayed": 2 * LAYERS}
    assert calls == ["no_grad", "no_grad"] * LAYERS, f"the default did not replay: {calls}"
    _assert_bitwise(grads, stock)


def test_past_the_memory_budget_the_recompute_runs_the_gemm():
    stock_calls, stock = _train_step("0")
    calls, grads = _train_step("0.000001")
    assert calls == stock_calls, calls
    _assert_bitwise(grads, stock)


def test_trainable_or_non_bf16_experts_never_replay():
    for dtype, trainable in ((torch.bfloat16, True), (torch.float32, False)):
        stock_calls, stock = _train_step("0", dtype, trainable)
        calls, grads = _train_step("0.5", dtype, trainable)
        assert calls == stock_calls, (dtype, trainable, calls)
        _assert_bitwise(grads, stock)


def test_a_non_reentrant_checkpoint_keeps_nothing():
    calls: list[str] = []
    layer = _ExpertLayer(calls)
    x = torch.randn(sum(COUNTS), HIDDEN, device=DEV, dtype=torch.bfloat16, requires_grad=True)
    offs = torch.cumsum(torch.tensor(COUNTS, device=DEV), 0).to(torch.int32)
    run = scoped_checkpoint_func(functools.partial(checkpoint, use_reentrant=False))
    with env_pinned(REPLAY_KNOB, "0.5"):
        run(layer, x, offs).float().sum().backward()
    # Its first pass runs grad-enabled and saves its own tensors; the replay must neither keep nor consume a product.
    assert calls[:2] == ["grad", "grad"] and set(calls) == {"grad"}, calls


@gpu_test_main(exact_world_size=1, prefix="expert_gemm_replay", partial_state=False)
def run(ctx) -> dict:
    log(f"Expert GEMM replay tests on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(
        checks, "recompute_replays_every_base_gemm_bitwise", test_the_recompute_replays_every_base_gemm_bitwise
    )
    record_check(checks, "default_replays_and_zero_turns_it_off", test_the_default_replays_and_zero_turns_it_off)
    record_check(
        checks, "past_the_budget_the_recompute_runs_the_gemm", test_past_the_memory_budget_the_recompute_runs_the_gemm
    )
    record_check(checks, "trainable_or_non_bf16_experts_never_replay", test_trainable_or_non_bf16_experts_never_replay)
    record_check(checks, "non_reentrant_checkpoint_keeps_nothing", test_a_non_reentrant_checkpoint_keeps_nothing)
    return {"checks": checks}


if __name__ == "__main__":
    raise SystemExit(run())
