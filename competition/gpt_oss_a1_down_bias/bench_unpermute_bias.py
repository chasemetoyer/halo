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

HIDDEN, INTERMEDIATE, EXPERTS, TOP_K, LAYERS = 2880, 2880, 32, 4, 24
WEIGHT_STD, BIAS_STD = 0.02, 0.5
ROUTINGS = ("balanced", "skewed")
EXPECTED_GATHERS = {"stock": 3, "bias": 1, "cand": 0}
MIN_8K_PROJECTED_GAIN_MS = 5.0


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
    report: dict = {"gathers": {arm: results[arm]["gathers"] for arm in ("stock", "bias", "cand")}}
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
    report["passed"] = report["gathers"] == EXPECTED_GATHERS and all(
        report[f"cand_vs_{base_arm}"][tensor]["mismatches"] == 0
        for base_arm in ("stock", "bias")
        for tensor in ("out", "d_hidden", "d_gate")
    )
    return report


def _bootstrap_ci95(diffs: list[float], resamples: int = 2000) -> list[float]:
    rng = torch.Generator().manual_seed(0)
    t_diffs = torch.tensor(diffs)
    boots = sorted(
        float(t_diffs[torch.randint(0, len(diffs), (len(diffs),), generator=rng)].median()) for _ in range(resamples)
    )
    return [round(boots[int(0.025 * resamples)], 4), round(boots[int(0.975 * resamples)], 4)]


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
        summary[phase] = {
            f"{arm_a}_ms": round(med_a, 4),
            f"{arm_b}_ms": round(med_b, 4),
            "saved_ms_per_call": round(med_diff, 4),
            "saved_pct": round(100.0 * med_diff / med_a, 2),
            "ci95_ms": _bootstrap_ci95(diffs),
        }
    # Bootstrap the per-block sum of phase deltas (fwd_bwd + no_grad) x 24 layers.
    step_diffs = [
        LAYERS * ((a_fb - b_fb) + (a_ng - b_ng))
        for a_fb, b_fb, a_ng, b_ng in zip(
            times[arm_a]["fwd_bwd"],
            times[arm_b]["fwd_bwd"],
            times[arm_a]["no_grad"],
            times[arm_b]["no_grad"],
            strict=True,
        )
    ]
    summary["projected_step_24x"] = {
        "saved_ms": round(statistics.median(step_diffs), 2),
        "ci95_ms": _bootstrap_ci95(step_diffs),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[8192, 2048])
    parser.add_argument("--blocks", type=int, default=30)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--revision", default="432f6649")
    args = parser.parse_args()

    layer = build_layer()
    out: dict = {
        "control_mode": f"path toggles on single commit ({args.revision})",
        "expected_gathers": EXPECTED_GATHERS,
        "cases": {},
    }
    prepared = []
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
            out["cases"][name] = {"correctness": corr}
            if not corr["passed"]:
                out["decision"] = {"verdict": "STOP", "reason": f"correctness/gather gate failed on {name}"}
                Path(args.output).write_text(json.dumps(out, indent=2))
                raise SystemExit(f"Correctness/gather gate failed on {name}: {corr}")
            prepared.append((name, case))

    for name, case in prepared:
        vs_bias = time_pair(layer, case, "bias", "cand", args.blocks, args.iters)
        vs_stock = time_pair(layer, case, "stock", "cand", args.blocks, args.iters)
        out["cases"][name]["cand_vs_bias"] = vs_bias
        out["cases"][name]["cand_vs_stock"] = vs_stock
        pb = vs_bias["projected_step_24x"]
        ps = vs_stock["projected_step_24x"]
        print(  # noqa: T201
            f"{name}: gathers={out['cases'][name]['correctness']['gathers']} "
            f"vs_bias={pb['saved_ms']:+.2f} ms [95% CI {pb['ci95_ms'][0]:+.2f}, {pb['ci95_ms'][1]:+.2f}] "
            f"vs_stock={ps['saved_ms']:+.2f} ms [95% CI {ps['ci95_ms'][0]:+.2f}, {ps['ci95_ms'][1]:+.2f}]",
            flush=True,
        )

    primary = out["cases"].get("8192-balanced", {}).get("cand_vs_bias", {}).get("projected_step_24x")
    advance = primary is not None and primary["saved_ms"] >= MIN_8K_PROJECTED_GAIN_MS and primary["ci95_ms"][0] > 0.0
    out["decision"] = {"verdict": "ADVANCE" if advance else "STOP", "primary_8192_balanced_vs_bias": primary}
    Path(args.output).write_text(json.dumps(out, indent=2))
    print(f"decision: {out['decision']}", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
