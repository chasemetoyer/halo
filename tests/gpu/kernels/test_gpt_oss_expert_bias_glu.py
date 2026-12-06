#!/usr/bin/env python
"""GptOss's grouped expert compute at gpt-oss-20b's widths, with its frozen gate and up biases read inside the
activation, matches the gathered-bias path bit for bit, forward and backward, and its warm-up compiles every binary
that path launches.

    torchrun --nproc_per_node=1 tests/gpu/kernels/test_gpt_oss_expert_bias_glu.py
"""

from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP

from halo.distributed.expert_parallel.families import gpt_oss
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.kernels import fused_glu, moe_permute
from halo.kernels.moe_permute import MoEExpertBiasGather
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.numerics import autograd_nodes
from tests.common.rank_log import log

HIDDEN, INTERMEDIATE, EXPERTS, TOP_K = 2880, 2880, 32, 4
TOKENS = (2048, 8192)
ROUTINGS = ("balanced", "skewed")
# Wide enough that most gate and up sums round in bf16, their exponents differing from the projections'.
BIAS_STD = 0.5
_GLU_KERNELS = (fused_glu._glu_fwd_kernel, fused_glu._glu_bwd_kernel)
_UNPERMUTE_KERNELS = (moe_permute._gather_reduce_kernel, moe_permute._weighted_unpermute_bwd_kernel)
_WARMED_KERNELS = _GLU_KERNELS + _UNPERMUTE_KERNELS


def _layer(*, frozen: bool = True) -> EPGptOssMoELayer:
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
        nn.init.normal_(parameter, std=BIAS_STD if name.endswith("_bias") else 0.02)
    layer = stubbed_rank_ep_layer(EPGptOssMoELayer, block.to(torch.bfloat16), 1, 1, 0, grouped=True)
    return layer.requires_grad_(not frozen)


def _receive(tokens: int, routing: str) -> tuple[torch.Tensor, ...]:
    """``(hidden states, [tokens, TOP_K] distinct local experts, fp32 gate weights, nonuniform upstream gradient)``:
    every expert alike, or Zipf-skewed with every fourth expert receiving no token."""
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    if routing == "balanced":
        experts = torch.arange(tokens, device="cuda").unsqueeze(1) * TOP_K + torch.arange(TOP_K, device="cuda")
        experts = experts % EXPERTS
    else:
        weights = 1.0 / torch.arange(1, EXPERTS + 1, device="cuda", dtype=torch.float32)
        weights[3::4] = 0.0
        experts = torch.multinomial(weights.expand(tokens, -1), TOP_K, generator=generator)
    hidden = torch.randn(tokens, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16)
    gate = torch.softmax(torch.randn(tokens, TOP_K, generator=generator, device="cuda"), dim=-1)
    grad = torch.randn(tokens, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16)
    return hidden, experts, gate, grad


def _gathered_path():
    return (
        patch.object(EPGptOssMoELayer, "_uses_fused_bias_glu", return_value=False),
        patch.object(EPGptOssMoELayer, "_uses_fused_unpermute_bias", return_value=False),
    )


def _compute(layer: EPGptOssMoELayer, hidden, experts, gate, grad) -> dict:
    """One forward and backward of the expert compute: its output, the hidden-state and gate-weight gradients, the
    autograd node names and how many bias tables the layer gathered."""
    hidden, gate = hidden.clone().requires_grad_(True), gate.clone().requires_grad_(True)
    with patch.object(MoEExpertBiasGather, "apply", wraps=MoEExpertBiasGather.apply) as gathers:
        out = layer._compute_experts(hidden, experts, gate, torch.bfloat16, recv_counts=None)
    nodes = {node.name() for node in autograd_nodes(out)}
    out.backward(grad)
    return {
        "tensors": (out.detach(), hidden.grad, gate.grad),
        "nodes": nodes,
        "gathers": gathers.call_count,
    }


def _mismatches(got: torch.Tensor, want: torch.Tensor) -> str:
    differ = got != want
    worst = (got.float() - want.float()).abs().max().item() if differ.any() else 0.0
    return f"{int(differ.sum())}/{got.numel()} differ, max |diff| {worst:.3g}"


def test_bias_reading_compute_is_bit_identical_to_the_gathered_path(
    layer: EPGptOssMoELayer, tokens: int, routing: str
):
    """The same projections, the same rounded sums and the same down projection, so the output and the gradients of the
    hidden states and gate weights agree bit for bit; the gate and up gathers are gone, the down one stays."""
    receive = _receive(tokens, routing)
    p1, p2 = _gathered_path()
    with p1, p2:
        gathered = _compute(layer, *receive)
    read = _compute(layer, *receive)
    names = ("out", "d_hidden", "d_gate_weights")
    report = "; ".join(
        f"{name} {_mismatches(got, want)}"
        for name, got, want in zip(names, read["tensors"], gathered["tensors"], strict=True)
    )
    log(f"  {tokens} tokens {routing}: {report}; bias tables gathered {gathered['gathers']} -> {read['gathers']}")
    assert "_FusedExpertBiasGLUBackward" in read["nodes"] and "_FusedGLUBackward" not in read["nodes"], read["nodes"]
    assert "_FusedGLUBackward" in gathered["nodes"], gathered["nodes"]
    assert (gathered["gathers"], read["gathers"]) == (3, 0)
    assert all(torch.equal(got, want) for got, want in zip(read["tensors"], gathered["tensors"], strict=True)), report


def _warmed_binaries() -> list[int]:
    return [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in _WARMED_KERNELS]


def _clear_warmed_binaries() -> None:
    for kernel in _WARMED_KERNELS:
        kernel.device_caches.clear()


def _warm(layer: EPGptOssMoELayer) -> tuple[list[int], list[str]]:
    """Binaries the layer's first-forward warm-up leaves compiled, from an empty cache, and the lines it logs."""
    _clear_warmed_binaries()
    with TestCase().assertLogs(gpt_oss.logger, level="INFO") as logged:
        layer._warm_expert_kernels(torch.device("cuda"), torch.bfloat16, HIDDEN, TOP_K)
    torch.cuda.synchronize()
    return _warmed_binaries(), logged.output


def _run_every_receive(layer: EPGptOssMoELayer) -> None:
    """Each receive as reentrant checkpointing runs it: a no-grad forward, then the forward and backward."""
    for tokens in TOKENS:
        for routing in ROUTINGS:
            hidden, experts, gate, grad = _receive(tokens, routing)
            with torch.no_grad():
                layer._compute_experts(hidden, experts, gate, torch.bfloat16, recv_counts=None)
            _compute(layer, hidden, experts, gate, grad)
    torch.cuda.synchronize()


def test_the_warm_up_compiles_every_binary_the_bias_reading_path_launches():
    """The biases are frozen before the first forward, so the warm-up runs the bias-reading kernels and says so; a binary
    first compiled at a later receive would stall a dispatched run's peers."""
    layer = _layer()
    warm, logged = _warm(layer)
    assert any(line.endswith("gate and up expert biases read inside the fused activation") for line in logged), logged
    assert any(line.endswith("down expert bias read inside MoEWeightedUnpermute") for line in logged), logged
    _run_every_receive(layer)
    assert _warmed_binaries() == warm, f"binaries after the warm-up {warm}, after every receive {_warmed_binaries()}"


def test_the_warm_up_check_sees_a_binary_left_cold():
    """The negative control: biases still trainable at the warm-up leave the bias-reading kernels uncompiled, the
    warm-up logs the gather and why, and the first receive after freezing compiles them."""
    layer = _layer(frozen=False)
    warm, logged = _warm(layer)
    assert any("gate and up expert biases gathered, since gate_bias requires grad" in line for line in logged), logged
    assert any("down expert bias gathered, since down_bias requires grad" in line for line in logged), logged
    layer.requires_grad_(False)
    _run_every_receive(layer)
    after = _warmed_binaries()
    assert all(late > early for late, early in zip(after, warm, strict=True)), (warm, after)


def _record_bit_identity(checks: dict[str, bool]) -> None:
    """Every receive against one layer, released when this returns."""
    layer = _layer()
    for tokens in TOKENS:
        for routing in ROUTINGS:
            record_check(
                checks,
                f"bias_reading_compute_is_bit_identical_to_the_gathered_path[{tokens}-{routing}]",
                lambda: test_bias_reading_compute_is_bit_identical_to_the_gathered_path(layer, tokens, routing),
            )


@gpu_test_main(exact_world_size=1, prefix="gpt_oss_expert_bias_glu", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    _record_bit_identity(checks)
    torch.cuda.empty_cache()
    record_check(
        checks,
        "the_warm_up_compiles_every_binary_the_bias_reading_path_launches",
        test_the_warm_up_compiles_every_binary_the_bias_reading_path_launches,
    )
    record_check(checks, "the_warm_up_check_sees_a_binary_left_cold", test_the_warm_up_check_sees_a_binary_left_cold)
    return {"checks": checks}


if __name__ == "__main__":
    run()
