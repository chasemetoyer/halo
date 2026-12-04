"""Profile stock Halo SFT of gpt-oss-20b with live, frozen sinks on one GPU at fixed lengths, shortest first. Per length,
a timed launch under the reference kit's recorder (median of five warmed steps, non-padding tokens/s, peak memory) and a
separate traced launch (attention share of GPU kernel time); a longer length runs only if its estimate fits the budget.
Every step Dynamo compiles in is flagged. The job's disk does not outlive it, so every number is printed. Run from
anywhere: ``python competition/gpt_oss_sinks/profile.py``."""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE

try:
    import orx_run as orx
except Exception:  # no helper: the run goes on and reports no progress
    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")

    class _Off:
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    sys.modules["orx_run"] = _Off()
    import orx_run as orx

REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CONFIG = HERE / "gpt-oss-20b-sft-live-sinks-1gpu.yaml"
SFT_SCRIPT = "scripts/training/sft.py"
RECORDER = "scripts/benchmarks/reference/recording.py"
# This folder's helpers run as modules from the snapshot root: run as scripts, the folder would come first on their
# path and this file, named profile.py, would stand in for the standard library's profile module that cProfile imports.
DATA_BUILDER = "competition.gpt_oss_sinks.build_data"
TRACER = "competition.gpt_oss_sinks.traced"
DEFAULT_LENGTHS = (2048, 8192)
WARMUP_STEPS = 5
MEASURED_STEPS = 5
# The traced launch records one step after the same warm-up; Halo's profiler always exports stacks and a memory
# timeline, which grow with the window.
PROFILER_WAIT, PROFILER_WARMUP, PROFILER_ACTIVE = 5, 1, 1
LAUNCH_TIMEOUT_S = 600
# Minutes from this driver's start the launches may use: the job's 30-minute cap less its image pull and staging.
DEFAULT_BUDGET_MIN = 24
# A longer length's launch is estimated from the shorter one's: its wall time plus its steps' extra time, with the step
# time scaled by the token ratio and this margin for the quadratic attention term.
ESTIMATE_MARGIN = 1.5
# A step this many times the launch's median is flagged as slow.
SLOW_STEP_RATIO = 1.5
# The BF16 checkpoint (about 42 GB) in the hub cache, plus the rows, traces and compile caches under the root.
MIN_FREE_DISK_GB = 64
MIN_AVAILABLE_RAM_GB = 64
MAX_BUSY_GPU_MIB = 1024
TOP_KERNELS = 15
LOG_TAIL_LINES = 40
# Above this share of kernel time without a launch record, the attribution by launching span means little.
MAX_UNLAUNCHED_SHARE = 0.05

STEP_LOG = re.compile(r"'loss': ")
ATTENTION_LOG = re.compile(r"\bAttention: (\S+)")
# Dynamo's INFO line for each frame it starts compiling, under TORCH_LOGS=dynamo; "[frame/n]" with n > 0 is a recompile.
COMPILE_LOG = re.compile(r"(?:\[(\d+/\d+(?:_\d+)?)\] .*)?torchdynamo start tracing (\S+)")
# Python frames of a compile inside a traced step.
COMPILE_FRAME = re.compile(r"convert_frame\.py\(\d+\): _compile$|compile_fx\.py\(\d+\): compile_fx")
TORCH_LOGS = "dynamo,recompiles"
# CPU-side spans a kernel's launch can sit in: torch.compile regions (FlexAttention is the one compiled call in this
# model), the backward of a compiled graph, and transformers' attention-interface frame (the compiled call plus the
# eager sink renorm and layout copy), present when the profiler records Python stacks.
COMPILED_REGION = re.compile(r"^(CompiledFunction$|Torch-Compiled Region|## Call CompiledFxGraph)")
COMPILED_BACKWARD = "CompiledFunctionBackward"
ATTENTION_FRAME = re.compile(r"\): (flex|eager|sdpa)_attention_forward$")
LAUNCH_CATEGORIES = {"cuda_runtime", "cuda_driver"}
SPAN_CATEGORIES = {"cpu_op", "user_annotation"}
BUCKETS = ("attention_forward", "attention_recompute", "attention_backward", "other")


def say(message: str) -> None:
    print(f"[profile] {message}", flush=True)  # noqa: T201 - stdout is what the run reports


def child_env() -> dict[str, str]:
    """The environment of every child: the snapshot's Halo first on the path, ahead of the image's own copy, Dynamo's
    compile lines on, and unbuffered output so they land between the step lines they happen between."""
    return {**os.environ, "PYTHONPATH": str(REPO_ROOT), "TORCH_LOGS": TORCH_LOGS, "PYTHONUNBUFFERED": "1"}


def run_child(label: str, command: Sequence[str], log: Path, timeout: float, run=None, env=None) -> tuple[int, str]:
    """Run ``command`` from the snapshot root, echoing its output prefixed with ``label`` and moving ``run``'s bar on
    each logged step; returns ``(exit code, output)``. A launch past ``timeout`` is killed and returns -9."""
    say(f"{label}: {' '.join(command)}")
    lines: list[str] = []
    with log.open("w") as handle:
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env={**child_env(), **(env or {})},
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        def pump() -> None:
            steps = 0
            for line in process.stdout:
                lines.append(line)
                handle.write(line)
                sys.stdout.write(f"[{label}] {line}")
                if run is not None and STEP_LOG.search(line):
                    steps += 1
                    run.step(steps)
            sys.stdout.flush()

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            code = -9
            say(f"{label}: killed after {timeout:.0f} s")
        reader.join(timeout=30)
    return code, "".join(lines)


def preflight(root: Path) -> dict:
    """Raise unless one idle GPU, enough disk and RAM, and the snapshot's Halo are what the launches will get."""
    gpus = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()
    )
    if len(gpus) != 1:
        raise SystemExit(f"this profile runs on exactly one GPU and sees {len(gpus)}: {gpus}")
    name, total_mib, used_mib = (field.strip() for field in gpus[0].split(","))
    if int(used_mib) > MAX_BUSY_GPU_MIB:
        raise SystemExit(f"the GPU already holds {used_mib} MiB: another process is on it")
    cache = Path(HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    free_gb = min(shutil.disk_usage(path).free / 1e9 for path in (root, cache))
    if free_gb < MIN_FREE_DISK_GB:
        raise SystemExit(
            f"{root} or the hub cache {cache} has {free_gb:.0f} GB free, under {MIN_FREE_DISK_GB}: point --root and "
            "HF_HOME at a larger volume"
        )
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    ram_gb = int(meminfo["MemAvailable"].split()[0]) * 1024 / 1e9
    if ram_gb < MIN_AVAILABLE_RAM_GB:
        raise SystemExit(f"{ram_gb:.0f} GB of host RAM available, under {MIN_AVAILABLE_RAM_GB}")
    halo_file = (
        subprocess.run(
            [sys.executable, "-c", "import halo; print(halo.__file__)"],
            cwd=REPO_ROOT,
            env=child_env(),
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    if not Path(halo_file).resolve().is_relative_to(REPO_ROOT):
        raise SystemExit(f"children import Halo from {halo_file}, not from the snapshot at {REPO_ROOT}")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    facts = {
        "gpu": name,
        "gpu_memory_mib": int(total_mib),
        "free_disk_gb": round(free_gb),
        "hub_cache": str(cache),
        "available_ram_gb": round(ram_gb),
        "halo": halo_file,
        "commit": commit or "not a git checkout",
        "root": str(root),
    }
    say("PREFLIGHT " + json.dumps(facts))
    return facts


def config_value(text: str, key: str) -> str:
    match = re.search(rf"^{key}: (\S+)$", text, flags=re.M)
    if match is None:
        raise SystemExit(f"{CONFIG} sets no {key}")
    return match.group(1)


def download_model(config_text: str) -> None:
    repo, revision = config_value(config_text, "model_name_or_path"), config_value(config_text, "model_revision")
    started = time.monotonic()
    path = snapshot_download(repo, revision=revision)
    say(f"DOWNLOADED {repo}@{revision} to {path} in {time.monotonic() - started:.0f} s")


def build_data(root: Path, lengths: Sequence[int], work: Path) -> dict[int, str]:
    """The kit's fixed rows per length, built in a child so this process never imports torch."""
    rows = WARMUP_STEPS + MEASURED_STEPS
    command = [sys.executable, "-m", DATA_BUILDER, "--root", str(root), "--seq", *map(str, lengths)]
    code, output = run_child("data", [*command, "--steps", str(rows)], work / "data.log", LAUNCH_TIMEOUT_S)
    if code != 0:
        raise SystemExit(f"the data build exited {code}")
    built = [json.loads(line.split("BUILT ", 1)[1]) for line in output.splitlines() if line.startswith("BUILT ")]
    say("DATA " + json.dumps(built))
    return {entry["seq"]: entry["dataset"] for entry in built}


def render_config(text: str, dataset: str, path: Path) -> Path:
    path.write_text(f"{text.rstrip()}\ndataset: {json.dumps(dataset)}\n")
    return path


def read_attention(output: str) -> str | None:
    """The backend the launch built its model with, from Halo's startup summary."""
    attention = ATTENTION_LOG.findall(output)
    return attention[-1] if attention else None


def compiles_by_step(output: str) -> dict[int, list[str]]:
    """The frames Dynamo starts compiling in each step, keyed by the step whose loss line follows them; step 1 also
    holds every compile of model load."""
    steps, compiles = 0, defaultdict(list)
    for line in output.splitlines():
        if STEP_LOG.search(line):
            steps += 1
        elif (match := COMPILE_LOG.search(line)) is not None:
            compiles[steps + 1].append(f"{match.group(2)} [{match.group(1) or '?'}]")
    return dict(compiles)


def compile_flags(output: str, step_times: Sequence[float] | None, first_read: int, label: str) -> dict:
    """Steps that compiled or ran slow, and a warning for each one at or past ``first_read``, the first step a number
    is read from."""
    compiles = compiles_by_step(output)
    flags = {
        "compiles_by_step": {str(step): names for step, names in sorted(compiles.items())},
        "compiling_read_steps": sorted(step for step in compiles if step >= first_read),
    }
    if step_times:
        median = statistics.median(step_times[first_read - 1 :])
        flags["slow_steps"] = [step for step, value in enumerate(step_times, 1) if value > SLOW_STEP_RATIO * median]
        flags["slow_read_steps"] = [step for step in flags["slow_steps"] if step >= first_read]
        if flags["slow_read_steps"]:
            say(f"WARNING: {label} steps {flags['slow_read_steps']} took over {SLOW_STEP_RATIO}x the median")
    if flags["compiling_read_steps"]:
        say(
            f"WARNING: {label} still compiled in read steps {flags['compiling_read_steps']}: {flags['compiles_by_step']}"
        )
    return flags


def timed_launch(seq: int, config: Path, work: Path, run, timeout: float) -> dict:
    """Median of the five warmed steps, non-padding tokens/s and peak memory from the kit's recorder."""
    result_file = work / f"timed-s{seq}.json"
    steps = WARMUP_STEPS + MEASURED_STEPS
    command = [
        sys.executable,
        RECORDER,
        SFT_SCRIPT,
        str(config),
        f"--max_length={seq}",
        f"--max_steps={steps}",
        f"--output_dir={work / f'timed-s{seq}'}",
    ]
    code, output = run_child(
        f"time-{seq}", command, work / f"timed-s{seq}.log", timeout, run, env={"REF_OUT": str(result_file)}
    )
    if code != 0 or not result_file.is_file():
        raise RuntimeError(f"the timed launch at {seq} exited {code} without a result")
    recorded = json.loads(result_file.read_text())
    if recorded["num_steps"] != steps or recorded["measured_from_step"] != WARMUP_STEPS + 1:
        raise RuntimeError(
            f"the recorder measured from step {recorded['measured_from_step']} of {recorded['num_steps']}; this "
            f"profile reads steps {WARMUP_STEPS + 1} to {steps}"
        )
    times = recorded["step_times_s"][WARMUP_STEPS:]
    tokens = recorded["tokens_per_step_list"][WARMUP_STEPS:]
    median = statistics.median(times)
    at_median = times.index(median)
    nonfinite = [
        index + 1
        for index, (loss, norm) in enumerate(zip(recorded["losses"], recorded["grad_norms"], strict=False))
        if not all(value is None or value == value and abs(value) != float("inf") for value in (loss, norm))
    ]
    point = {
        "seq": seq,
        "batch": 1,
        "attention": read_attention(output),
        "measured_steps": f"{WARMUP_STEPS + 1}-{steps}",
        "step_times_s": [round(value, 4) for value in recorded["step_times_s"]],
        "median_step_s": round(median, 4),
        "tokens_per_step": tokens,
        "non_padding_tokens_per_s_at_median": round(tokens[at_median] / median, 1),
        "non_padding_tokens_per_s_window": round(recorded["tokens_per_second_per_gpu"], 1),
        "peak_allocated_gib": round(recorded["peak_mem_allocated_gib"], 2),
        "peak_reserved_gib": round(recorded["peak_mem_reserved_gib"], 2),
        "losses": recorded["losses"],
        "grad_norms": recorded["grad_norms"],
        "nonfinite_steps": nonfinite,
        **compile_flags(output, recorded["step_times_s"], WARMUP_STEPS + 1, f"time-{seq}"),
        "gpu": recorded["gpu_name"],
        "versions": recorded["versions"],
    }
    say("TIMED " + json.dumps(point))
    if nonfinite:
        say(f"WARNING: non-finite loss or grad norm at steps {nonfinite} of the timed launch at {seq}")
    run.row(
        "timed",
        seq=seq,
        attention=point["attention"],
        median_step_s=point["median_step_s"],
        tokens_per_s=point["non_padding_tokens_per_s_at_median"],
        peak_allocated_gib=point["peak_allocated_gib"],
        peak_reserved_gib=point["peak_reserved_gib"],
    )
    return point


class Spans:
    """Merged time intervals per CPU thread; ``covers`` says whether one holds a timestamp."""

    def __init__(self) -> None:
        self._raw: dict[tuple, list[tuple[float, float]]] = defaultdict(list)
        self._merged: dict[tuple, list[tuple[float, float]]] = {}
        self._starts: dict[tuple, list[float]] = {}

    def add(self, event: dict) -> None:
        self._raw[(event["pid"], event["tid"])].append((event["ts"], event["ts"] + event.get("dur", 0)))

    def freeze(self) -> Spans:
        for thread, spans in self._raw.items():
            merged: list[tuple[float, float]] = []
            for start, end in sorted(spans):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], end))
                else:
                    merged.append((start, end))
            self._merged[thread] = merged
            self._starts[thread] = [start for start, _ in merged]
        return self

    def covers(self, thread: tuple, ts: float) -> bool:
        spans = self._merged.get(thread)
        if not spans:
            return False
        index = bisect.bisect_right(self._starts[thread], ts) - 1
        return index >= 0 and spans[index][1] >= ts

    def __len__(self) -> int:
        return sum(len(spans) for spans in self._raw.values())


def attention_share(trace: Path) -> dict:
    """GPU kernel time per bucket over the traced step(s), attributed through each kernel's launching CPU thread and
    the spans around that launch: forward on the training thread, recompute and backward on the autograd thread."""
    with gzip.open(trace, "rt") as handle:
        events = [event for event in json.load(handle)["traceEvents"] if event.get("ph") == "X"]
    launches, kernels = {}, []
    compiled, backward, frames = Spans(), Spans(), Spans()
    step_threads, step_count, compile_frames = set(), 0, 0
    for event in events:
        category, name = event.get("cat", ""), event.get("name", "")
        if category == "kernel":
            kernels.append(event)
        elif category in LAUNCH_CATEGORIES and "correlation" in event.get("args", {}):
            launches[event["args"]["correlation"]] = ((event["pid"], event["tid"]), event["ts"])
        elif category == "python_function":
            if ATTENTION_FRAME.search(name):
                frames.add(event)
            elif COMPILE_FRAME.search(name):
                compile_frames += 1
        elif category not in SPAN_CATEGORIES:
            continue
        elif name.startswith("ProfilerStep#"):
            step_threads.add((event["pid"], event["tid"]))
            step_count += 1
        elif COMPILED_BACKWARD in name:
            backward.add(event)
        elif COMPILED_REGION.match(name):
            compiled.add(event)
    if step_count == 0 or len(step_threads) != 1:
        raise RuntimeError(f"{trace}: expected ProfilerStep spans on one thread, found {step_count} on {step_threads}")
    if not kernels:
        raise RuntimeError(f"{trace}: the trace holds no GPU kernel")
    if len(compiled) + len(frames) == 0:
        raise RuntimeError(f"{trace}: no compiled region or attention frame, so no kernel can be attributed")
    compiled, backward, frames = compiled.freeze(), backward.freeze(), frames.freeze()
    (main_thread,) = step_threads
    time_us: dict[str, float] = defaultdict(float)
    compiled_us: dict[str, float] = defaultdict(float)
    by_name: dict[tuple[str, str], float] = defaultdict(float)
    unlaunched = unattributed_templates = 0
    unlaunched_us = 0.0
    for kernel in kernels:
        launch = launches.get(kernel.get("args", {}).get("correlation"))
        bucket, in_compiled = "other", False
        if launch is None:
            unlaunched += 1
            unlaunched_us += kernel["dur"]
        else:
            thread, ts = launch
            in_compiled = compiled.covers(thread, ts)
            if backward.covers(thread, ts):
                bucket, in_compiled = "attention_backward", True
            elif in_compiled or frames.covers(thread, ts):
                bucket = "attention_forward" if thread == main_thread else "attention_recompute"
        if bucket == "other" and kernel["name"].startswith("triton_tem_"):
            unattributed_templates += 1
        time_us[bucket] += kernel["dur"]
        compiled_us[bucket] += kernel["dur"] if in_compiled else 0.0
        by_name[(bucket, kernel["name"])] += kernel["dur"]
    total = sum(time_us.values())
    attention = total - time_us["other"]
    result = {
        "trace": trace.name,
        "steps": step_count,
        "kernels": len(kernels),
        "kernel_ms_per_step": round(total / 1e3 / step_count, 2),
        "share_of_kernel_time": {bucket: round(time_us[bucket] / total, 4) for bucket in BUCKETS},
        "ms_per_step": {bucket: round(time_us[bucket] / 1e3 / step_count, 2) for bucket in BUCKETS},
        "compiled_ms_per_step": {bucket: round(compiled_us[bucket] / 1e3 / step_count, 2) for bucket in BUCKETS[:3]},
        "attention_share": round(attention / total, 4),
        "spans": {"compiled": len(compiled), "compiled_backward": len(backward), "attention_frames": len(frames)},
        "kernels_without_launch": unlaunched,
        "kernel_share_without_launch": round(unlaunched_us / total, 4),
        "unattributed_template_kernels": unattributed_templates,
        "compile_frames_in_trace": compile_frames,
        "top_kernels": [
            {"bucket": bucket, "name": name[:120], "ms_per_step": round(us / 1e3 / step_count, 3)}
            for (bucket, name), us in sorted(by_name.items(), key=lambda item: -item[1])[:TOP_KERNELS]
        ],
    }
    if compile_frames:
        say(f"WARNING: the traced step holds {compile_frames} compile frames, so it is not a warmed step")
    if unattributed_templates:
        say(f"WARNING: {unattributed_templates} triton_tem_ kernels launched outside every attributed span")
    if unlaunched_us / total > MAX_UNLAUNCHED_SHARE:
        say(f"WARNING: {unlaunched_us / total:.1%} of kernel time has no launch record, so its bucket is unknown")
    return result


def traced_launch(seq: int, config: Path, work: Path, run, timeout: float) -> dict:
    trace_dir = work / f"trace-s{seq}"
    command = [
        sys.executable,
        "-m",
        TRACER,
        SFT_SCRIPT,
        str(config),
        f"--max_length={seq}",
        f"--max_steps={PROFILER_WAIT + PROFILER_WARMUP + PROFILER_ACTIVE}",
        f"--output_dir={work / f'traced-s{seq}'}",
        "--enable_torch_profiler=true",
        f"--profiler_wait={PROFILER_WAIT}",
        f"--profiler_warmup={PROFILER_WARMUP}",
        f"--profiler_active={PROFILER_ACTIVE}",
        f"--profiler_output_dir={trace_dir}",
    ]
    code, output = run_child(f"trace-{seq}", command, work / f"traced-s{seq}.log", timeout, run)
    traces = sorted(trace_dir.glob("*.trace.json.gz"))
    if code != 0 or len(traces) != 1:
        raise RuntimeError(f"the traced launch at {seq} exited {code} with traces {[path.name for path in traces]}")
    share = {"seq": seq, "attention": read_attention(output), **attention_share(traces[0])}
    share["flex_compiled"] = share["spans"]["compiled"] > 0
    share.update(compile_flags(output, None, PROFILER_WAIT + PROFILER_WARMUP + 1, f"trace-{seq}"))
    say("TRACE " + json.dumps(share))
    run.row(
        "trace",
        seq=seq,
        attention_forward=share["share_of_kernel_time"]["attention_forward"],
        attention_recompute=share["share_of_kernel_time"]["attention_recompute"],
        attention_backward=share["share_of_kernel_time"]["attention_backward"],
        kernel_ms_per_step=share["kernel_ms_per_step"],
    )
    return share


def estimate_s(kind: str, seq: int, walls: dict[tuple[str, int], float], timed: Sequence[dict]) -> float | None:
    """A launch's wall time, from the same kind of launch at the next shorter length (None at the shortest): its wall
    time plus its steps' extra time at the token ratio, with ``ESTIMATE_MARGIN``."""
    shorter = [length for (done, length) in walls if done == kind and length < seq]
    if not shorter:
        return None
    base = max(shorter)
    scale = seq / base * ESTIMATE_MARGIN
    median = next((point["median_step_s"] for point in timed if point["seq"] == base), None)
    if median is None:
        return walls[(kind, base)] * scale
    steps = WARMUP_STEPS + MEASURED_STEPS if kind == "time" else PROFILER_WAIT + PROFILER_WARMUP + PROFILER_ACTIVE
    return walls[(kind, base)] + steps * median * (scale - 1)


def main(argv: Sequence[str] | None = None) -> int:
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, nargs="+", default=list(DEFAULT_LENGTHS))
    parser.add_argument("--root", type=Path, help="scratch directory (default: $HALO_DATA_ROOT or the temp directory)")
    parser.add_argument(
        "--budget-min",
        type=float,
        default=DEFAULT_BUDGET_MIN,
        help="minutes from this driver's start the launches may use; a launch whose estimate does not fit is skipped",
    )
    args = parser.parse_args(argv)
    deadline = started + args.budget_min * 60
    root = (args.root or Path(os.environ.get("HALO_DATA_ROOT") or tempfile.gettempdir())) / "gpt-oss-sinks"
    root.mkdir(parents=True, exist_ok=True)
    work = root / time.strftime("run-%Y%m%dT%H%M%S")
    work.mkdir()
    lengths = sorted(args.seq)
    launches = (
        ("time", timed_launch, WARMUP_STEPS + MEASURED_STEPS, "timed"),
        ("trace", traced_launch, PROFILER_WAIT + PROFILER_WARMUP + PROFILER_ACTIVE, "traced"),
    )
    orx.plan(
        [
            {"phase": "setup"},
            {"phase": "download"},
            {"phase": "data"},
            *(
                {"phase": f"{kind}-{seq}", "of": total, "unit": "steps"}
                for seq in lengths
                for kind, _, total, _ in launches
            ),
            {"phase": "report"},
        ]
    )
    run = orx.progress(phase="setup")
    config_text = CONFIG.read_text()
    summary = {"preflight": preflight(root), "timed": [], "traced": []}
    run.phase("download")
    download_model(config_text)
    run.phase("data")
    datasets = build_data(root, lengths, work)
    configs = {seq: render_config(config_text, datasets[seq], work / f"s{seq}.yaml") for seq in lengths}
    # Both launches of a length before the next length, so a budget that runs out still leaves complete lengths. A
    # failed launch is reported and the rest still run; the exit code says whether any failed.
    failed, skipped, walls = [], [], {}
    for seq in lengths:
        for kind, launch, total, key in launches:
            stage, remaining = f"{kind}-{seq}", deadline - time.monotonic()
            estimate = estimate_s(kind, seq, walls, summary["timed"])
            if remaining <= 0 or (estimate is not None and estimate > remaining):
                skipped.append(stage)
                say(
                    f"SKIPPED {stage}: estimated {estimate or 0:.0f} s with {max(remaining, 0):.0f} s of the budget left"
                )
                continue
            run.phase(stage, total=total, unit="steps")
            begin = time.monotonic()
            try:
                summary[key].append(launch(seq, configs[seq], work, run, min(LAUNCH_TIMEOUT_S, remaining)))
            except (RuntimeError, OSError, KeyError, ValueError) as error:
                failed.append(stage)
                say(f"FAILED {stage}: {error}")
                log = work / f"{key}-s{seq}.log"
                if log.is_file():
                    say("log tail:\n" + "\n".join(log.read_text(errors="replace").splitlines()[-LOG_TAIL_LINES:]))
            finally:
                walls[(kind, seq)] = time.monotonic() - begin
                say(f"WALL {stage} {walls[(kind, seq)]:.0f} s, {deadline - time.monotonic():.0f} s of the budget left")
    run.phase("report")
    elapsed = round(time.monotonic() - started)
    walls_s = {f"{kind}-{seq}": round(value) for (kind, seq), value in walls.items()}
    say(
        "SUMMARY "
        + json.dumps({**summary, "failed": failed, "skipped": skipped, "walls_s": walls_s, "driver_s": elapsed})
    )
    traced_by_seq = {traced["seq"]: traced for traced in summary["traced"]}
    for timed in summary["timed"]:
        line = (
            f"seq {timed['seq']}: {timed['attention']}, median step {timed['median_step_s']} s, "
            f"{timed['non_padding_tokens_per_s_at_median']} tok/s, peak {timed['peak_allocated_gib']} GiB allocated / "
            f"{timed['peak_reserved_gib']} GiB reserved; compiled in steps {list(timed['compiles_by_step'])}, "
            f"in read steps {timed['compiling_read_steps']}"
        )
        if (traced := traced_by_seq.get(timed["seq"])) is not None:
            shares = traced["share_of_kernel_time"]
            line += (
                f"; compiled flex in trace: {traced['flex_compiled']}; attention of GPU kernel time: forward "
                f"{shares['attention_forward']:.1%}, recompute {shares['attention_recompute']:.1%}, backward "
                f"{shares['attention_backward']:.1%} (all {traced['attention_share']:.1%}); compile frames in the "
                f"traced step: {traced['compile_frames_in_trace']}"
            )
        say(line)
    if skipped:
        say(f"skipped for time: {skipped}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
