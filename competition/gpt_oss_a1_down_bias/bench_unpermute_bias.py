#!/usr/bin/env python
"""Paired single-layer A/B/C microbenchmark and bit-identity gate for gpt-oss ``down_proj_bias`` fusion in
``MoEWeightedUnpermute`` (``layer._compute_experts``: sort -> grouped FFN -> weighted unpermute).

Arms (all toggled cleanly on the same warmed layer, inputs, routing, and upstream gradient):
- ``stock``: gathers gate, up, and down biases (3 gathers/call).
- ``bias``: reads gate/up biases in fused GLU, gathers down bias (1 gather/call, c4c31285).
- ``cand``: reads gate/up biases in fused GLU AND down bias in ``MoEWeightedUnpermute`` (0 gathers/call).

Usage:
    python competition/gpt_oss_a1_down_bias/bench_unpermute_bias.py --output /tmp/unpermute-bias.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.kernels.moe_permute import MoEExpertBiasGather
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.models import TINY_GPTOSS_CONFIG

HIDDEN, INTERMEDIATE, EXPERTS, TOP_K = 2880, 2880, 32, 4
WEIGHT_STD, BIAS_STD = 0.02, 0.5
ROUTINGS = ("balanced", "skewed")


def build_layer() -> EPGptOssMoELayer:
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
    for name, param in block.named_parameters():
        nn.init.normal_(param, std=BIAS_STD if name.endswith("_bias") else WEIGHT_STD)
    layer = stubbed_rank_ep_layer(EPGptOssMoELayer, block.to(torch.bfloat16), 1, 1, 0, grouped=True)
    return layer.requires_grad_(False)


def build_case(tokens: int, routing: str) -> dict:
    gen = torch.Generator(device="cuda").manual_seed(10 * tokens + ROUTINGS.index(routing))
    hidden = torch.randn(tokens, HIDDEN, generator=gen, device="cuda", dtype=torch.bfloat16)
    if routing == "balanced":
        experts = (
            torch.arange(tokens, device="cuda").unsqueeze(1) * TOP_K + torch.arange(TOP_K, device="cuda")
        ) % EXPERTS
    else:
        weights = 1.0 / torch.arange(1, EXPERTS + 1, device="cuda", dtype=torch.float32)
        weights[3::4] = 0.0
        experts = torch.multinomial(weights.expand(tokens, -1), TOP_K, generator=gen)
    gate = torch.softmax(torch.randn(tokens, TOP_K, generator=gen, device="cuda"), dim=-1)
    grad = torch.randn(tokens, HIDDEN, generator=gen, device="cuda", dtype=torch.bfloat16)
    return {"tokens": tokens, "routing": routing, "hidden": hidden, "experts": experts, "gate": gate, "grad": grad}


@contextlib.contextmanager
def arm_mode(arm: str):
    if arm == "stock":
        with (
            patch.object(EPGptOssMoELayer, "_uses_fused_bias_glu", return_value=False),
            patch.object(EPGptOssMoELayer, "_uses_fused_unpermute_bias", return_value=False),
        ):
            yield
    elif arm == "bias":
        with patch.object(EPGptOssMoELayer, "_uses_fused_unpermute_bias", return_value=False):
            yield
    elif arm == "cand":
        yield
    else:
        raise ValueError(f"Unknown arm: {arm}")


def run_once(
    layer: EPGptOssMoELayer, case: dict, *, backward: bool
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    hidden = case["hidden"].clone().requires_grad_(backward)
    gate = case["gate"].clone().requires_grad_(backward)
    out = layer._compute_experts(hidden, case["experts"], gate, torch.bfloat16, recv_counts=None)
    if not backward:
        return out.detach(), None, None
    d_hidden, d_gate = torch.autograd.grad(out, (hidden, gate), case["grad"])
    return out.detach(), d_hidden.detach(), d_gate.detach()


def check_correctness(layer: EPGptOssMoELayer, case: dict) -> dict:
    results = {}
    for arm in ("stock", "bias", "cand"):
        with arm_mode(arm), patch.object(MoEExpertBiasGather, "apply", wraps=MoEExpertBiasGather.apply) as gathers:
            out, dh, dg = run_once(layer, case, backward=True)
            results[arm] = {"out": out, "d_hidden": dh, "d_gate": dg, "gathers": gathers.call_count}
    report = {}
    for base_arm in ("stock", "bias"):
        comp = {}
        for tensor_name in ("out", "d_hidden", "d_gate"):
            got, want = results["cand"][tensor_name], results[base_arm][tensor_name]
            differ = got != want
            comp[tensor_name] = {
                "mismatches": int(differ.sum().item()),
                "numel": got.numel(),
                "max_abs_diff": float((got.float() - want.float()).abs().max().item()) if differ.any() else 0.0,
            }
        report[f"cand_vs_{base_arm}"] = comp
    report["gathers"] = {arm: results[arm]["gathers"] for arm in ("stock", "bias", "cand")}
    return report


def time_pair(layer: EPGptOssMoELayer, case: dict, arm_a: str, arm_b: str, blocks: int, iters: int) -> dict:
    for arm in (arm_a, arm_b):
        with arm_mode(arm):
            for _ in range(3):
                run_once(layer, case, backward=True)
                with torch.no_grad():
                    run_once(layer, case, backward=False)
    torch.cuda.synchronize()

    times = {arm_a: {"fwd_bwd": [], "no_grad": []}, arm_b: {"fwd_bwd": [], "no_grad": []}}
    for block_idx in range(blocks):
        order = (arm_a, arm_b) if block_idx % 2 == 0 else (arm_b, arm_a)
        for arm in order:
            with arm_mode(arm):
                marks = [[torch.cuda.Event(enable_timing=True) for _ in range(2)] for _ in range(iters)]
                ng_marks = [[torch.cuda.Event(enable_timing=True) for _ in range(2)] for _ in range(iters)]
                for s, e in marks:
                    s.record()
                    run_once(layer, case, backward=True)
                    e.record()
                with torch.no_grad():
                    for s, e in ng_marks:
                        s.record()
                        run_once(layer, case, backward=False)
                        e.record()
                torch.cuda.synchronize()
                times[arm]["fwd_bwd"].append(statistics.median(s.elapsed_time(e) for s, e in marks))
                times[arm]["no_grad"].append(statistics.median(s.elapsed_time(e) for s, e in ng_marks))

    summary = {}
    for phase in ("fwd_bwd", "no_grad"):
        a_vals, b_vals = times[arm_a][phase], times[arm_b][phase]
        diffs = [a - b for a, b in zip(a_vals, b_vals, strict=True)]
        med_a, med_b = statistics.median(a_vals), statistics.median(b_vals)
        med_diff = statistics.median(diffs)
        rng = torch.Generator().manual_seed(0)
        t_diffs = torch.tensor(diffs)
        boots = sorted(
            float(t_diffs[torch.randint(0, len(diffs), (len(diffs),), generator=rng)].median()) for _ in range(2000)
        )
        summary[phase] = {
            f"{arm_a}_ms": round(med_a, 4),
            f"{arm_b}_ms": round(med_b, 4),
            "saved_ms_per_call": round(med_diff, 4),
            "saved_pct": round(100.0 * med_diff / med_a, 2),
            "ci95_ms": [round(boots[50], 4), round(boots[1949], 4)],
            "projected_step_24x_ms": round(24.0 * med_diff, 2),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[8192, 2048])
    parser.add_argument("--blocks", type=int, default=30)
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args()

    layer = build_layer()
    out: dict = {"cases": {}}
    for tokens in args.tokens:
        for routing in ROUTINGS:
            name = f"{tokens}-{routing}"
            case = build_case(tokens, routing)
            for arm in ("stock", "bias", "cand"):
                with arm_mode(arm):
                    run_once(layer, case, backward=True)
                    with torch.no_grad():
                        run_once(layer, case, backward=False)
            torch.cuda.synchronize()

            corr = check_correctness(layer, case)
            vs_bias = time_pair(layer, case, "bias", "cand", args.blocks, args.iters)
            vs_stock = time_pair(layer, case, "stock", "cand", args.blocks, args.iters)
            out["cases"][name] = {"correctness": corr, "cand_vs_bias": vs_bias, "cand_vs_stock": vs_stock}
            print(  # noqa: T201
                f"{name}: gathers={corr['gathers']} "
                f"vs_bias(fwd_bwd={vs_bias['fwd_bwd']['saved_ms_per_call']:+.4f} ms/call, "
                f"no_grad={vs_bias['no_grad']['saved_ms_per_call']:+.4f} ms/call, "
                f"proj_step={24 * (vs_bias['fwd_bwd']['saved_ms_per_call'] + vs_bias['no_grad']['saved_ms_per_call']):+.2f} ms) "
                f"vs_stock(proj_step={24 * (vs_stock['fwd_bwd']['saved_ms_per_call'] + vs_stock['no_grad']['saved_ms_per_call']):+.2f} ms)",
                flush=True,
            )

    Path(args.output).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
