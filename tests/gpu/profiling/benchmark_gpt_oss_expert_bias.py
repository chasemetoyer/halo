#!/usr/bin/env python
"""gpt-oss-20b's grouped expert FFN (gate, up, activation, down) on one GPU, forward and backward: stock Halo, which
gathers each expert bias to ``[rows, M]`` and adds it, against the frozen gate and up biases read by expert id inside
the fused activation. Both sides share one layer, its inputs, routing and upstream gradient; timed blocks alternate which
side runs first, and every profiler session follows the last timed block. The record holds every per-call time, each
block's SM clock and power, peak memory, bit-identity counts and a profiler census of the bias gathers and adds, and
applies the decision rule fixed before the run (:func:`decide`).

    python tests/gpu/profiling/benchmark_gpt_oss_expert_bias.py --output expert-bias.json --trace-dir traces
"""

import argparse
import contextlib
import gzip
import json
import random
import shutil
import statistics
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.kernels.moe_permute import MoEExpertBiasGather
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.common.models import TINY_GPTOSS_CONFIG
from tests.common.numerics import autograd_nodes
from tests.gpu.profiling.measurement import ClockSampler, gpu_state, run_record, write_record

# gpt-oss-20b's expert block: hidden and intermediate width, experts, experts per token.
HIDDEN, INTERMEDIATE, EXPERTS, TOP_K = 2880, 2880, 32, 4
SIDES = {
    "stock": "Stock Halo: bias gathered to [rows, M], then added",
    "candidate": "Bias read by expert id inside the activation",
}
ROUTINGS = ("balanced", "skewed")
PRIMARY_CASE = "8192-balanced"
# The decision rule's materiality bound: a case whose saving is confidently below this regresses.
REGRESSION_BOUND = -0.01
BOOTSTRAP_RESAMPLES = 10_000
PROFILED_CALLS = 3
# NVML's SM clock and board power during every timed block: under a power cap, the GEMMs' clock follows the mix.
CLOCK_SAMPLE_SECONDS = 0.005
# Weights as the GEMM tests draw them; biases wide enough that most gate and up sums round in bf16.
WEIGHT_STD, BIAS_STD = 0.02, 0.5


def build_layer() -> EPGptOssMoELayer:
    """One grouped-GEMM rank holding all 32 experts, every parameter frozen as the attention-LoRA recipe leaves it."""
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
        nn.init.normal_(parameter, std=BIAS_STD if name.endswith("_bias") else WEIGHT_STD)
    layer = stubbed_rank_ep_layer(EPGptOssMoELayer, block.to(torch.bfloat16), 1, 1, 0, grouped=True)
    return layer.requires_grad_(False)


def route(tokens: int, routing: str, generator: torch.Generator) -> torch.Tensor:
    """``[tokens, TOP_K]`` distinct expert ids: every expert alike, or Zipf-skewed with every fourth expert empty."""
    if routing == "balanced":
        slots = torch.arange(tokens, device="cuda").unsqueeze(1) * TOP_K + torch.arange(TOP_K, device="cuda")
        return slots % EXPERTS
    weights = 1.0 / torch.arange(1, EXPERTS + 1, device="cuda", dtype=torch.float32)
    weights[3::4] = 0.0
    return torch.multinomial(weights.expand(tokens, -1), TOP_K, generator=generator)


def build_case(layer: EPGptOssMoELayer, tokens: int, routing: str) -> dict:
    """The FFN's inputs as ``_compute_experts_grouped`` hands them: tokens sorted by expert (a leaf, so the backward
    stops at its gradient), int32 group ends, int64 expert ids, and a nonuniform upstream gradient."""
    generator = torch.Generator(device="cuda").manual_seed(10 * tokens + ROUTINGS.index(routing))
    hidden = torch.randn(tokens, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16)
    experts = route(tokens, routing, generator)
    gate_weights = torch.softmax(torch.randn(tokens, TOP_K, generator=generator, device="cuda"), dim=-1)
    sorted_tokens, offs, _, _, sorted_expert_ids, _ = layer._sort_tokens_for_grouped_mm(
        hidden, experts, gate_weights, recv_counts=None
    )
    rows = sorted_tokens.shape[0]
    return {
        "tokens": tokens,
        "routing": routing,
        "x": sorted_tokens.detach().requires_grad_(True),
        "offs": offs,
        "expert_ids": sorted_expert_ids,
        "grad_out": torch.randn(rows, HIDDEN, generator=generator, device="cuda", dtype=torch.bfloat16),
        "rows_per_expert": torch.bincount(sorted_expert_ids, minlength=EXPERTS).tolist(),
    }


def side(name: str):
    """Stock forces the gathered-bias branch; the candidate leaves the layer to pick the bias read."""
    if name == "stock":
        return patch.object(EPGptOssMoELayer, "_uses_fused_bias_glu", return_value=False)
    return contextlib.nullcontext()


def ffn_forward(layer: EPGptOssMoELayer, case: dict) -> torch.Tensor:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        return layer._grouped_expert_ffn(case["x"], case["offs"], case["expert_ids"], torch.bfloat16)


def ffn_backward(out: torch.Tensor, case: dict) -> torch.Tensor:
    """The tokens' gradient alone: every expert weight is frozen, so only the dX GEMMs and the activation run."""
    return torch.autograd.grad(out, case["x"], case["grad_out"])[0]


def warm(layer: EPGptOssMoELayer, case: dict, calls: int) -> None:
    """Compile and load every kernel both passes launch, outside any timed region."""
    for _ in range(calls):
        ffn_backward(ffn_forward(layer, case), case)
        with torch.no_grad():
            ffn_forward(layer, case)
    torch.cuda.synchronize()


def time_block(layer: EPGptOssMoELayer, case: dict, iters: int) -> dict[str, list[float]]:
    """Milliseconds per call, one sample per call: forward and backward split by CUDA events, then the no-grad forward
    reentrant checkpointing runs first."""
    warm(layer, case, calls=2)
    marks = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(iters)]
    for start, mid, end in marks:
        start.record()
        out = ffn_forward(layer, case)
        mid.record()
        ffn_backward(out, case)
        end.record()
    no_grad_marks = [[torch.cuda.Event(enable_timing=True) for _ in range(2)] for _ in range(iters)]
    with torch.no_grad():
        for start, end in no_grad_marks:
            start.record()
            ffn_forward(layer, case)
            end.record()
    torch.cuda.synchronize()
    return {
        "forward": [start.elapsed_time(mid) for start, mid, _ in marks],
        "backward": [mid.elapsed_time(end) for _, mid, end in marks],
        "fwd_bwd": [start.elapsed_time(end) for start, _, end in marks],
        "no_grad_forward": [start.elapsed_time(end) for start, end in no_grad_marks],
    }


def peak_bytes(layer: EPGptOssMoELayer, case: dict) -> dict[str, int]:
    """Allocator peak above what was allocated before the call, for the forward and backward and for the no-grad
    forward, each measured on a warm call."""

    def above(step) -> int:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        step()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - before

    def no_grad_forward():
        with torch.no_grad():
            ffn_forward(layer, case)

    return {
        "fwd_bwd": above(lambda: ffn_backward(ffn_forward(layer, case), case)),
        "no_grad_forward": above(no_grad_forward),
    }


def mismatches(got: torch.Tensor, want: torch.Tensor) -> dict:
    differ = got != want
    return {
        "mismatches": int(differ.sum()),
        "numel": got.numel(),
        "max_abs_diff": (got.float() - want.float()).abs().max().item() if differ.any() else 0.0,
    }


def correctness(layer: EPGptOssMoELayer, case: dict) -> dict:
    """Both sides on the same inputs: element mismatches of the output and the tokens' gradient, which autograd nodes
    each graph holds and how many bias tables each forward gathered."""
    results, paths = {}, {}
    for name in SIDES:
        with side(name), patch.object(MoEExpertBiasGather, "apply", wraps=MoEExpertBiasGather.apply) as gathers:
            out = ffn_forward(layer, case)
            nodes = sorted({node.name() for node in autograd_nodes(out)})
            results[name] = (out.detach(), ffn_backward(out, case))
        paths[name] = {"bias_tables_gathered": gathers.call_count, "autograd_nodes": nodes}
    (stock_out, stock_dx), (candidate_out, candidate_dx) = results["stock"], results["candidate"]
    return {
        "out": mismatches(candidate_out, stock_out),
        "d_tokens": mismatches(candidate_dx, stock_dx),
        "paths": paths,
    }


def _kernel_category(name: str) -> str:
    """A readable bucket for a CUDA kernel name."""
    lowered = name.lower()
    if "_glu_fwd_kernel" in lowered:
        return "fused activation, forward"
    if "_glu_bwd_kernel" in lowered:
        return "fused activation, backward"
    if "indexselect" in lowered or "index_select" in lowered or "gather_kernel" in lowered:
        return "bias gather (index_select)"
    if "gemm" in lowered or "cutlass" in lowered or "nvjet" in lowered or "xmma" in lowered:
        return "grouped GEMM"
    if "add" in lowered and "elementwise" in lowered:
        return "elementwise add"
    return "other"


def _trace_events(prof, keep: Path | None) -> list[dict]:
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "trace.json"
        prof.export_chrome_trace(str(path))
        if keep is not None:
            with path.open("rb") as raw, gzip.open(keep, "wb") as packed:
                shutil.copyfileobj(raw, packed)
        return json.loads(path.read_text())["traceEvents"]


def profile_side(layer: EPGptOssMoELayer, case: dict, name: str, trace_path: Path | None) -> dict:
    """Per forward, the ``[experts, width]`` bias-table gathers and the ``[rows, width]`` adds the CPU ops show; per
    forward and backward, each CUDA kernel's count and device microseconds. The forward-and-backward trace is kept."""
    rows, width = case["x"].shape[0], HIDDEN
    with side(name):
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as forward_prof:
            for _ in range(PROFILED_CALLS):
                ffn_forward(layer, case)
            torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as full_prof:
            for _ in range(PROFILED_CALLS):
                ffn_backward(ffn_forward(layer, case), case)
            torch.cuda.synchronize()
    ops = [event for event in _trace_events(forward_prof, None) if event.get("cat") == "cpu_op"]

    def per_forward(op: str, first_dims: list[list[int]]) -> float:
        hits = [e for e in ops if e["name"] == op and e.get("args", {}).get("Input Dims", [])[:2] == first_dims]
        return len(hits) / PROFILED_CALLS

    kernels = [event for event in _trace_events(full_prof, trace_path) if event.get("cat") == "kernel"]
    counts, micros = Counter(), Counter()
    for kernel in kernels:
        counts[kernel["name"]] += 1
        micros[kernel["name"]] += kernel["dur"]
    by_category = Counter()
    for kernel_name, total in micros.items():
        by_category[_kernel_category(kernel_name)] += total / PROFILED_CALLS
    return {
        "per_forward": {
            "bias_table_gathers": per_forward("aten::index_select", [[EXPERTS, width], []]),
            "row_adds": per_forward("aten::add", [[rows, width], [rows, width]]),
        },
        "per_fwd_bwd_kernel_us_by_category": dict(by_category),
        "per_fwd_bwd_kernels": {
            kernel_name: {"calls": counts[kernel_name] / PROFILED_CALLS, "us": micros[kernel_name] / PROFILED_CALLS}
            for kernel_name in counts
        },
    }


def paired_saving(stock: list[float], candidate: list[float]) -> dict:
    """Per block, the candidate's relative saving ``(stock - candidate) / stock`` of the two block medians; its median
    over blocks with a 95% percentile-bootstrap interval, resampling blocks."""
    savings = [(s - c) / s for s, c in zip(stock, candidate, strict=True)]
    rng = random.Random(0)
    resampled = sorted(statistics.median(rng.choices(savings, k=len(savings))) for _ in range(BOOTSTRAP_RESAMPLES))
    low, high = resampled[int(0.025 * BOOTSTRAP_RESAMPLES)], resampled[int(0.975 * BOOTSTRAP_RESAMPLES) - 1]
    return {"median": statistics.median(savings), "ci95": [low, high], "per_block": savings}


def block_clock(samples: list[tuple[float, int, float]]) -> dict:
    """The median SM clock and board power of one timed block's NVML samples."""
    return {
        "sm_clock_mhz": statistics.median(clock for _, clock, _ in samples) if samples else None,
        "power_w": statistics.median(power for _, _, power in samples) if samples else None,
        "samples": len(samples),
    }


def run_blocks(layer: EPGptOssMoELayer, case: dict, blocks: int, iters: int, baseline: str, variant: str) -> dict:
    """``blocks`` paired blocks of the ``baseline`` and ``variant`` sides; even blocks run the baseline first, odd ones
    the variant. Returns every per-call sample, each block's medians, SM clock and power, and the variant's paired
    saving per metric."""
    samples = {"baseline": [], "variant": []}
    clocks = {"baseline": [], "variant": []}
    for block in range(blocks):
        order = [("baseline", baseline), ("variant", variant)]
        for role, name in order if block % 2 == 0 else reversed(order):
            with side(name), ClockSampler(CLOCK_SAMPLE_SECONDS) as sampler:
                samples[role].append(time_block(layer, case, iters))
            clocks[role].append(block_clock(sampler.samples))
    metrics = ("fwd_bwd", "forward", "backward", "no_grad_forward")
    medians = {
        role: {metric: [statistics.median(block[metric]) for block in samples[role]] for metric in metrics}
        for role in samples
    }
    return {
        "sides": {"baseline": baseline, "variant": variant},
        "samples_ms": samples,
        "block_medians_ms": medians,
        "clocks_by_block": clocks,
        "saving": {
            metric: paired_saving(medians["baseline"][metric], medians["variant"][metric]) for metric in metrics
        },
    }


def decide(cases: dict) -> dict:
    """The rule fixed before the run. ADVANCE needs bit-identical outputs and gradients in every case, the primary case's
    forward-and-backward saving interval above zero, and no case whose interval lies wholly below
    :data:`REGRESSION_BOUND`. STOP on a mismatch or a primary interval wholly below zero; otherwise INCONCLUSIVE."""
    exact = all(
        case["correctness"][tensor]["mismatches"] == 0 for case in cases.values() for tensor in ("out", "d_tokens")
    )
    low, high = cases[PRIMARY_CASE]["timing"]["saving"]["fwd_bwd"]["ci95"]
    regressions = [
        name for name, case in cases.items() if case["timing"]["saving"]["fwd_bwd"]["ci95"][1] < REGRESSION_BOUND
    ]
    if not exact or high < 0:
        verdict = "STOP"
    elif low > 0 and not regressions:
        verdict = "ADVANCE TO FULL-MODEL TEST"
    else:
        verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "bit_exact": exact, "primary_ci95": [low, high], "regressions": regressions}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True, help="JSON record to write")
    parser.add_argument("--trace-dir", help="where to keep one gzipped forward-and-backward trace per case and side")
    parser.add_argument("--tokens", type=int, nargs="+", default=[2048, 8192])
    parser.add_argument("--blocks", type=int, default=30, help="paired blocks per case")
    parser.add_argument("--iters", type=int, default=20, help="timed calls per side per block")
    parser.add_argument("--warmup", type=int, default=5, help="untimed calls per side before the first block")
    parser.add_argument("--revision", default="", help="the tree's commit and diff hash, recorded as given")
    args = parser.parse_args()
    trace_dir = Path(args.trace_dir) if args.trace_dir else None
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "run": run_record(),
        "config": {
            "revision": args.revision,
            "hidden": HIDDEN,
            "intermediate": INTERMEDIATE,
            "experts": EXPERTS,
            "top_k": TOP_K,
            "blocks": args.blocks,
            "iters": args.iters,
            "warmup": args.warmup,
            "sides": SIDES,
            "primary_case": PRIMARY_CASE,
            "regression_bound": REGRESSION_BOUND,
        },
        "cases": {},
    }
    layer = build_layer()
    cases = [(f"{tokens}-{routing}", tokens, routing) for tokens in args.tokens for routing in ROUTINGS]
    for name, tokens, routing in cases:
        case = build_case(layer, tokens, routing)
        for side_name in SIDES:
            with side(side_name):
                warm(layer, case, args.warmup)
        entry = {
            "tokens": tokens,
            "routing": routing,
            "rows": case["x"].shape[0],
            "rows_per_expert": case["rows_per_expert"],
            "correctness": correctness(layer, case),
            "peak_bytes": {},
        }
        for side_name in SIDES:
            with side(side_name):
                entry["peak_bytes"][side_name] = peak_bytes(layer, case)
        entry["timing"] = run_blocks(layer, case, args.blocks, args.iters, "stock", "candidate")
        if name == PRIMARY_CASE:
            # A/A: stock against itself through the same blocks bounds what the method calls a saving by chance.
            record["control_stock_vs_stock"] = run_blocks(layer, case, args.blocks, args.iters, "stock", "stock")
        record["cases"][name] = entry
        saving = entry["timing"]["saving"]["fwd_bwd"]
        clocks = {
            role: statistics.median(block["sm_clock_mhz"] for block in entry["timing"]["clocks_by_block"][role])
            for role in ("baseline", "variant")
        }
        print(
            f"{name}: fwd+bwd saving {saving['median']:+.2%} (95% CI {saving['ci95'][0]:+.2%} to "
            f"{saving['ci95'][1]:+.2%}); out mismatches {entry['correctness']['out']['mismatches']}, d_tokens "
            f"mismatches {entry['correctness']['d_tokens']['mismatches']}; median SM clock stock "
            f"{clocks['baseline']:.0f} MHz, candidate {clocks['variant']:.0f} MHz",
            flush=True,
        )
        write_record(args.output, record)
    # Every profiler session after the last timed block, so none precedes a timed one.
    for name, tokens, routing in cases:
        case = build_case(layer, tokens, routing)
        record["cases"][name]["profile"] = {
            side_name: profile_side(
                layer, case, side_name, trace_dir / f"{name}-{side_name}.json.gz" if trace_dir is not None else None
            )
            for side_name in SIDES
        }
        write_record(args.output, record)
    record["decision"] = decide(record["cases"])
    record["state_at_end"] = gpu_state()
    write_record(args.output, record)
    print(f"decision: {record['decision']}", flush=True)


if __name__ == "__main__":
    main()
