"""Turns the final 12-point A/B record (final.json) into the numbers the submission states, so no number is typed.

Follows the kit's build_result_block: points in row order with the kit's labels, the headline baseline is the geometric
mean of the base rates over the points both sides fit, and the headline value is that baseline times the row gain
(judge_row: the geometric mean of the speedups, a point within noise counted as 1.0). Rates keep the kit's decimals
(_rate_digits: 1 for tokens per second at these rates), rounded against the head: baselines up, head values down.

    python3 build_numbers.py final.json out_dir
"""

import json
import math
import statistics
import sys
from pathlib import Path

ROW_ORDER = [(1024, 1), (1024, 32), (2048, 1), (2048, 32), (4096, 1), (4096, 16), (8192, 1), (8192, 8),
             (16384, 1), (16384, 4), (32768, 1), (32768, 2)]  # fmt: skip
BATCH_ONE = 1


def label(seq: int, batch: int) -> str:
    name = f"seq {seq // 1024}k"
    return f"{name}, batch 1" if batch == BATCH_ONE else f"{name}, largest batch that fits ({batch})"


def round_up(x: float, digits: int = 1) -> float:
    scale = 10**digits
    return math.ceil(x * scale - 1e-9) / scale


def round_down(x: float, digits: int = 1) -> float:
    scale = 10**digits
    return math.floor(x * scale + 1e-9) / scale


def main() -> int:
    record = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    rows, problems = [], []
    for seq, batch in ROW_ORDER:
        point = record["points"].get(f"{seq}x{batch}")
        if point is None or not point.get("verdict"):
            problems.append(f"{seq}x{batch}: no verdict")
            continue
        verdict, summary = point["verdict"], point.get("summary", {})
        base_ms = summary.get("base", {}).get("median_step_s")
        head_ms = summary.get("head", {}).get("median_step_s")
        rows.append(
            {
                "key": f"{seq}x{batch}",
                "label": label(seq, batch),
                "base_fits": verdict.get("base_fits"),
                "head_fits": verdict.get("head_fits"),
                "base_rate": verdict.get("base_rate"),
                "head_rate": verdict.get("head_rate"),
                "base_repeats": verdict.get("base_repeats"),
                "head_repeats": verdict.get("head_repeats"),
                "speedup": verdict.get("speedup"),
                "within_noise": verdict.get("within_noise"),
                "noise_margin": verdict.get("noise_margin"),
                "fit_problems": verdict.get("fit_problems"),
                "checks": verdict.get("checks"),
                "base_peak_gib": verdict.get("base_peak_allocated_gib"),
                "head_peak_gib": verdict.get("head_peak_allocated_gib"),
                "base_reserved_gib": summary.get("base", {}).get("peak_reserved_gib"),
                "head_reserved_gib": summary.get("head", {}).get("peak_reserved_gib"),
                "base_ttfs_s": verdict.get("base_time_to_first_step_s"),
                "head_ttfs_s": verdict.get("head_time_to_first_step_s"),
                "base_step_ms": None if base_ms is None else base_ms * 1000,
                "head_step_ms": None if head_ms is None else head_ms * 1000,
                "saved_ms": None if base_ms is None or head_ms is None else (base_ms - head_ms) * 1000,
                "exact_vs_base": point.get("exact_vs_base"),
            }
        )
    row = record.get("row") or {}
    measured = [r for r in rows if r["base_fits"] and r["head_fits"]]
    gain = row.get("gain")
    baseline = statistics.geometric_mean([r["base_rate"] for r in measured]) if measured else None
    numbers = {
        "status": record.get("status"),
        "abort": record.get("abort"),
        "problems": problems,
        "row": row,
        "headline": {
            "baseline": None if baseline is None else round_up(baseline),
            "value": None if baseline is None or gain is None else round_down(baseline * gain),
            "gain": gain,
            "baseline_exact": baseline,
            "value_exact": None if baseline is None or gain is None else baseline * gain,
        },
        "points": rows,
        "manifest_points": [
            {"label": r["label"], "baseline": round_up(r["base_rate"]), "value": round_down(r["head_rate"])}
            for r in measured
        ],
        "within_noise": [r["label"] for r in rows if r["within_noise"]],
        "not_exact": [r["label"] for r in rows if (r["exact_vs_base"] or {}).get("exact") is not True],
        "gpu": record.get("gpu"),
    }
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1) + "\n")
    lines = ["| point | base tok/s | head tok/s | speedup | within noise | step ms base → head | peak GiB base → head | bit-exact |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        exact = (r["exact_vs_base"] or {}).get("exact")
        lines.append(
            f"| {r['label']} | {round_up(r['base_rate'])} | {round_down(r['head_rate'])} | {r['speedup']:.4f} | "
            f"{'yes' if r['within_noise'] else 'no'} (margin {r['noise_margin']:.2%}) | "
            f"{r['base_step_ms']:.1f} → {r['head_step_ms']:.1f} | {r['base_peak_gib']:.2f} → {r['head_peak_gib']:.2f} | "
            f"{'yes' if exact else exact} |"
        )
    (out / "points-table.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: numbers[k] for k in ("status", "abort", "problems", "headline", "within_noise", "not_exact")}, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
