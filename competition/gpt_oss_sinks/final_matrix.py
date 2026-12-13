"""Final matched A/B of the 1-GPU live-sinks recipe at the 12 SFT step-time points, base and head on one H200.

Every child is one launch of run.sh (the submission's reproduce command) in an exported tree of either commit. Each
point follows the kit's own plan (compare.launch_plan and launching.launch): one discarded warm-up launch per side, the
side measured first warming up last, then three timed pairs whose order alternates with the point's index and the
repeat. The kit's judge_point and judge_row (imported from the base tree) give each point's verdict and the gain.
Every launch's batch digests, losses and grad norms are compared bit for bit with the first base launch's. Records go
under --out.
"""

import argparse
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

# (seq, batch): batch 1 and the stock recipe's largest fitting batch from the kit's search (P0 at 8K, R2 elsewhere),
# the paths the head has never run on a GPU first, so a failure ends the job early.
POINTS = (
    (8192, 1),
    (8192, 8),
    (32768, 2),
    (1024, 32),
    (2048, 1),
    (2048, 32),
    (4096, 1),
    (4096, 16),
    (16384, 1),
    (16384, 4),
    (32768, 1),
    (1024, 1),
)
# Seconds one launch of the point is expected to take, from the stock search's launches on an HF H200 (R2) and P2 at 8K;
# a point starts only if the driver's budget holds all its launches at this length.
EXPECTED_LAUNCH_S = {
    (8192, 1): 65,
    (8192, 8): 110,
    (32768, 2): 120,
    (1024, 32): 70,
    (2048, 1): 55,
    (2048, 32): 95,
    (4096, 1): 60,
    (4096, 16): 140,
    (16384, 1): 175,
    (16384, 4): 210,
    (32768, 1): 90,
    (1024, 1): 56,
}
SIDES = ("base", "head")
REPEATS = 3
OOM_MARKERS = ("CUDA out of memory", "OutOfMemoryError", "out of memory")
MAX_BUSY_GPU_MIB = 2048


def point_schedule(index: int) -> list[tuple[str, str]]:
    """The kit's order for the point at ``index``: pairs alternate as in compare.launch_plan, and the warm-ups run
    every other side first and the first measured side last, as in launching.launch."""
    timed = []
    for repeat in range(REPEATS):
        timed += SIDES if (index + repeat) % 2 == 0 else SIDES[::-1]
    warm = [side for side in SIDES if side != timed[0]] + [timed[0]]
    return [("warmup", side) for side in warm] + [("timed", side) for side in timed]


def gpu_state() -> dict:
    """The one visible GPU, which must be an idle H200."""
    rows = subprocess.run(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.total,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().splitlines()
    if len(rows) != 1:
        raise RuntimeError(f"expected one GPU, found {rows}")
    uuid, name, total, used = (value.strip() for value in rows[0].split(","))
    if "H200" not in name:
        raise RuntimeError(f"expected an H200, found {name}")
    if int(used) > MAX_BUSY_GPU_MIB:
        raise RuntimeError(f"the H200 holds {used} MiB before a launch")
    return {"uuid": uuid, "name": name, "total_mib": int(total), "used_mib": int(used)}


def run_child(tree: Path, script: Path, root: Path, seq: int, batch: int, directory: Path, timeout: int) -> dict:
    """One launch of run.sh in ``tree``; the outcome is fits, oom, timeout or error."""
    directory.mkdir(parents=True)
    env = os.environ.copy()
    env.pop("HALO_MOE_GEMM_REPLAY_MEMORY_FRACTION", None)
    env.update(SEQ=str(seq), BATCH=str(batch), REF_ROOT=str(root), RUN_DIR=str(directory), PYTHONUNBUFFERED="1")
    log = directory / "launch.log"
    started = time.monotonic()
    with log.open("w") as stream:
        process = subprocess.Popen(
            ["bash", str(script)],
            cwd=tree,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            code = None
    seconds = time.monotonic() - started
    shutil.rmtree(directory / "trainer", ignore_errors=True)
    text = log.read_text(errors="replace")
    recording = directory / "recording.json"
    result = {"exit_code": code, "seconds": round(seconds, 3)}
    if code == 0 and recording.is_file():
        return result | {"outcome": "fits", "recording": json.loads(recording.read_text())}
    if code is None:
        return result | {"outcome": "timeout"}
    if any(marker in text for marker in OOM_MARKERS):
        return result | {"outcome": "oom"}
    return result | {"outcome": "error", "log_tail": text[-3000:]}


def exact_against_base(records: list[dict], reference: dict | None) -> dict:
    """Whether every fitting launch trained the base's batches to the base's losses and grad norms, bit for bit."""
    if reference is None:
        return {"exact": None, "reason": "no fitting base launch"}
    mismatches = []
    for record in records:
        for key in ("batch_digests", "losses", "grad_norms"):
            if record[key] != reference[key]:
                mismatches.append(key)
    return {"exact": not mismatches, "mismatched_keys": sorted(set(mismatches)), "launches_compared": len(records)}


def run(args) -> int:
    deadline = time.monotonic() + args.driver_seconds
    sys.path.insert(0, str(args.base_tree))
    from scripts.benchmarks.reference.judging import judge_point, judge_row  # noqa: PLC0415
    from scripts.benchmarks.reference.rows import CHECKS, Point  # noqa: PLC0415

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    trees = {"base": args.base_tree, "head": args.head_tree}
    first = gpu_state()
    report = {"gpu": first, "points": {}, "children": [], "row": None, "status": "running"}
    summary = out / "final.json"

    def save() -> None:
        staged = summary.with_suffix(".tmp")
        staged.write_text(json.dumps(report, indent=1) + "\n")
        staged.replace(summary)

    save()
    for index, (seq, batch) in enumerate(POINTS):
        key = f"{seq}x{batch}"
        schedule = point_schedule(index)
        point = report["points"][key] = {
            "seq": seq,
            "batch": batch,
            "order": [f"{phase}-{side}" for phase, side in schedule],
            "launches": {"base": [], "head": []},
        }
        if deadline - time.monotonic() < len(schedule) * EXPECTED_LAUNCH_S[(seq, batch)]:
            point["skipped"] = "driver budget exhausted before this point"
            save()
            continue
        for number, (phase, side) in enumerate(schedule):
            remaining = int(deadline - time.monotonic())
            if remaining < 60:
                point["incomplete"] = "driver budget exhausted mid-point"
                break
            gpu = gpu_state()
            if gpu["uuid"] != first["uuid"]:
                raise RuntimeError("the visible H200 changed between launches")
            directory = out / key / f"{number:02d}-{phase}-{side}"
            child = run_child(
                trees[side], args.script, args.root, seq, batch, directory, min(remaining, args.child_seconds)
            )
            entry = {"point": key, "phase": phase, "side": side, "dir": str(directory)} | {
                k: v for k, v in child.items() if k != "recording"
            }
            report["children"].append(entry)
            print(f"[final] {key} {phase} {side}: {child['outcome']} ({child['seconds']:.0f}s)", flush=True)
            if phase == "timed":
                point["launches"][side].append(child.get("recording"))
            else:
                point[f"warmup_{side}"] = child["outcome"]
            if child["outcome"] != "fits":
                # Any launch that does not fit fails the row, so the job stops here instead of spending on the rest.
                report["status"] = "aborted"
                report["abort"] = {"point": key, "phase": phase, "side": side, "outcome": child["outcome"]}
                point["verdict"] = None
                save()
                print(f"[final] aborted: {json.dumps(report['abort'])}", flush=True)
                return 2
            save()
        base, head = point["launches"]["base"], point["launches"]["head"]
        if len(base) == len(head) == REPEATS:
            verdict = judge_point(Point(seq, batch), base, head, CHECKS)
            point["verdict"] = verdict
            reference = next((r for r in base if r is not None), None)
            fitting = [r for r in base + head if r is not None]
            point["exact_vs_base"] = exact_against_base(fitting, reference)
            rates = {side: [r["tokens_per_second_per_gpu"] for r in runs if r] for side, runs in (("base", base), ("head", head))}
            steps = {
                side: [statistics.median(r["step_times_s"][5:]) for r in runs if r]
                for side, runs in (("base", base), ("head", head))
            }
            point["summary"] = {
                side: {
                    "median_tok_s": statistics.median(rates[side]) if rates[side] else None,
                    "median_step_s": statistics.median(steps[side]) if steps[side] else None,
                    "peak_allocated_gib": max((r["peak_mem_allocated_gib"] for r in runs if r), default=None),
                    "peak_reserved_gib": max((r["peak_mem_reserved_gib"] for r in runs if r), default=None),
                }
                for side, runs in (("base", base), ("head", head))
            }
        else:
            point["verdict"] = None
        save()
    verdicts = [p["verdict"] for p in report["points"].values() if p.get("verdict")]
    report["row"] = judge_row(verdicts) if verdicts else None
    report["points_judged"] = len(verdicts)
    report["status"] = "complete" if len(verdicts) == len(POINTS) else "incomplete"
    save()
    return 0 if report["status"] == "complete" else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base-tree", "head-tree", "script", "root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--driver-seconds", type=int, required=True)
    parser.add_argument("--child-seconds", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        for index, (seq, batch) in enumerate(POINTS):
            for number, (phase, side) in enumerate(point_schedule(index)):
                print(json.dumps({"point": f"{seq}x{batch}", "n": number, "phase": phase, "side": side}))  # noqa: T201
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
