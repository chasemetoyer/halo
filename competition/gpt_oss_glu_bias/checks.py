"""The checks behind the gpt-oss expert-bias verdict, run from a Halo tree inside a Halo image. ``cpu`` runs ruff and
the whole CPU tier (one pytest-shard slice of it with ``--shard i/N``, the targeted tests alone with
``--targeted-only``), then, given ``--base-tree``, the same ruff over
the base and every failing test again on both trees: a failure the base shares belongs to the base or the host. ``gpu``
runs the single-GPU tests that pin the fused activation and gpt-oss's expert biases, then the benchmark. Each step logs
to ``--out``, and ``summary.json`` is rewritten after every step. From the tree's root:
``python -m competition.gpt_oss_glu_bias.checks gpu --out DIR``."""

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree

from competition.gpt_oss_glu_bias.launches import run_logged, verify_halo_from, verify_idle_gpu
from tests.common.reporting import parse_result
from tests.gpu.manifest import MANIFEST

REPO_ROOT = Path(__file__).resolve().parents[2]
# The CPU tests this change adds, then the existing ones that pin the fused activation, its gates and its warm-up; the
# whole tier runs them, and the summary counts them apart.
TARGETED_CPU_TESTS = (
    "tests/cpu/kernels/test_fused_glu_expert_bias.py",
    "tests/cpu/parallelism/test_gpt_oss_expert_bias_glu.py",
    "tests/cpu/kernels/test_clamped_glu_variants.py",
    "tests/cpu/parallelism/test_fused_glu_activation_gates.py",
    "tests/cpu/parallelism/test_ep_activation_warmup.py",
    "tests/cpu/conventions",
)
# (script, arguments): the GPU tests this change adds or extends, then the stock kernel across the MoE families and a
# trainable gpt-oss expert bias, which must keep the gathered add.
GPU_TESTS = (
    ("tests/gpu/kernels/test_fused_glu.py", ()),
    ("tests/gpu/kernels/test_gpt_oss_expert_bias_glu.py", ()),
    ("tests/gpu/kernels/test_family_kernel_stack_numerics.py", ("--family", "gpt_oss")),
    ("tests/gpu/kernels/test_liger_family_kernels.py", ()),
    ("tests/gpu/parallelism/ep/test_gptoss_expert_bias_grad.py", ()),
)
BENCHMARK = "tests/gpu/profiling/benchmark_gpt_oss_expert_bias.py"
LINT_STEPS = (
    ("ruff-check", ["ruff", "check", "--output-format=concise", "."]),
    ("ruff-format", ["ruff", "format", "--check", "."]),
)
# A JUnit testcase's child tags, most severe first: one that failed and then errored in teardown counts as an error.
OUTCOME_TAGS = (("error", "error"), ("failure", "failed"), ("skipped", "skipped"))
FAILING = ("failed", "error")
# One pytest run of the whole CPU tier, about 2.3 hours on 16 workers; a run killed past it leaves no JUnit report to
# classify.
PYTEST_TIMEOUT_S = 3 * 3600
# Halo's test ports lie between 20000 and the kernel's ephemeral floor; Linux ships the floor at 32768.
PORT_RANGE = Path("/proc/sys/net/ipv4/ip_local_port_range")
LINUX_PORT_RANGE = "32768 60999"


def say(message: str) -> None:
    print(f"[checks] {message}", flush=True)  # noqa: T201 - stdout is what the run reports


def run_step(out: Path, name: str, command: list[str], timeout: float, tree: Path = REPO_ROOT) -> dict:
    """Run ``command`` from ``tree`` with its output in ``<name>.log``; a step killed past ``timeout`` records exit
    code None."""
    say(f"{name}: {' '.join(command)}")
    exit_code, seconds = run_logged(command, tree, out / f"{name}.log", timeout)
    say(f"{name}: exit {exit_code} after {seconds:.1f} s")
    return {
        "name": name,
        "command": command,
        "tree": str(tree),
        "exit_code": exit_code,
        "seconds": round(seconds, 1),
        "log": f"{name}.log",
    }


def node_id(classname: str, name: str, tree: Path) -> str:
    """A JUnit testcase's pytest node id: the longest prefix of its dotted class name that is a file of ``tree``, then
    the rest of it (a test class) and the test's name. A collection error names its module in ``name`` alone."""
    parts = classname.split(".") if classname else name.split(".")
    for cut in range(len(parts), 0, -1):
        path = Path(*parts[:cut]).with_suffix(".py")
        if (tree / path).is_file():
            return "::".join([path.as_posix(), *parts[cut:], *([name] if classname else [])])
    return f"{classname}::{name}"


def junit_outcomes(report: Path, tree: Path) -> dict[str, str]:
    """Each testcase of a pytest JUnit report by node id, with its outcome: passed, failed, error or skipped."""
    outcomes = {}
    for case in ElementTree.parse(report).getroot().iter("testcase"):
        tags = {child.tag for child in case}
        outcome = next((kind for tag, kind in OUTCOME_TAGS if tag in tags), "passed")
        identity = node_id(case.get("classname", ""), case.get("name", ""), tree)
        # A test that failed and then errored in teardown appears twice; the worse outcome stands.
        if outcomes.get(identity) not in FAILING:
            outcomes[identity] = outcome
    return outcomes


def totals(outcomes: dict[str, str]) -> dict:
    counts = {kind: 0 for kind in ("passed", "failed", "error", "skipped")}
    for outcome in outcomes.values():
        counts[outcome] += 1
    return {**counts, "failing": sorted(test for test, outcome in outcomes.items() if outcome in FAILING)}


def gpu_test_verdict(log: Path, exit_code: int | None) -> dict:
    """What a GPU test reported: its result line, a skip it declared (exit 0 and a ``SKIP:`` line, as the manifest
    launcher reads it), or an error when it printed neither."""
    text = log.read_text(errors="replace")
    result = parse_result(text)
    if result is not None:
        return result
    if exit_code == 0 and any("SKIP:" in line for line in text.splitlines()):
        return {"status": "skip"}
    return {"status": "error", "error": "the test printed no result line"}


def widen_port_range() -> dict:
    """Move the kernel's ephemeral ports to Linux's default range, as Halo's port pool needs; returns the range before
    and after, and the error when this container may not change it."""
    before = PORT_RANGE.read_text().split()
    try:
        PORT_RANGE.write_text(LINUX_PORT_RANGE)
    except OSError as error:
        return {"name": "port-range", "before": before, "after": before, "error": str(error)}
    return {"name": "port-range", "before": before, "after": PORT_RANGE.read_text().split()}


def pytest_step(
    out: Path, name: str, targets: list[str], workers: int, tree: Path = REPO_ROOT, options: tuple[str, ...] = ()
) -> tuple[dict, dict]:
    """One pytest run of ``targets`` from ``tree`` under ``-m cpu``, with ``options`` added; returns the step, with its
    totals, and every testcase's outcome."""
    report = out / f"{name}.xml"
    command = ["pytest", "-m", "cpu", *targets, *options, "-ra", f"--junitxml={report}", "-n", str(workers)]
    step = run_step(out, name, command, timeout=PYTEST_TIMEOUT_S, tree=tree)
    outcomes = junit_outcomes(report, tree) if report.exists() else {}
    step["junit"] = totals(outcomes) if outcomes else None
    return step, outcomes


def classify(failing: list[str], candidate: dict[str, str], base: dict[str, str], base_tree: Path) -> dict:
    """Each test that failed the tier, by what its reruns on both trees show: failing here only (a regression),
    failing on both (the base's or the host's), passing on the rerun here (flaky under load), or new in this tree."""
    verdicts = {"regression": [], "fails on base too": [], "passed on rerun": [], "new in this tree": []}
    for test in failing:
        if candidate.get(test) not in FAILING:
            verdicts["passed on rerun"].append(test)
        elif not (base_tree / test.split("::")[0]).is_file():
            verdicts["new in this tree"].append(test)
        elif base.get(test) in FAILING:
            verdicts["fails on base too"].append(test)
        else:
            verdicts["regression"].append(test)
    return verdicts


def pytest_shard_options(shard: str) -> tuple[str, ...]:
    """pytest-shard's options for ``i/N``: the i-th (0-based) of N disjoint slices of the collected tests, split by a
    hash of each test's node id, so N containers given 0/N to N-1/N run every test once."""
    index, count = (int(part) for part in shard.split("/"))
    if not 0 <= index < count:
        raise ValueError(f"--shard {shard}: the index must lie in [0, {count})")
    return (f"--shard-id={index}", f"--num-shards={count}")


def cpu_steps(
    out: Path, workers: int, base_tree: Path | None, widen_ports: bool, targeted_only: bool, shard: str | None = None
) -> Iterator[dict]:
    """Ruff over the tree and the base, the Hub files the tier reads, the whole tier (or its ``shard``, ``i/N``) or the
    targeted tests alone, then every failing test rerun on both trees and classified."""
    for name, command in LINT_STEPS:
        yield run_step(out, name, command, timeout=600)
        if base_tree is not None:
            yield run_step(out, f"{name}-base", command, timeout=600, tree=base_tree)
    yield run_step(out, "hub-seed", [sys.executable, "-m", "tests.common.hub_seed"], timeout=1800)
    if widen_ports:
        yield widen_port_range()
    if targeted_only:
        step, outcomes = pytest_step(out, "cpu-targeted", list(TARGETED_CPU_TESTS), workers)
    else:
        options = pytest_shard_options(shard) if shard else ()
        step, outcomes = pytest_step(out, "cpu-tier", ["tests/cpu"], workers, options=options)
    targeted = {test: outcome for test, outcome in outcomes.items() if test.startswith(TARGETED_CPU_TESTS)}
    step["targeted"] = totals(targeted) if targeted else None
    yield step
    failing = step["junit"]["failing"] if step["junit"] else []
    if base_tree is None or not failing:
        return
    rerun, candidate = pytest_step(out, "rerun-candidate", failing, workers)
    yield rerun
    on_base = [test for test in failing if (base_tree / test.split("::")[0]).is_file()]
    base: dict[str, str] = {}
    if on_base:
        rerun_base, base = pytest_step(out, "rerun-base", on_base, workers, tree=base_tree)
        yield rerun_base
    yield {"name": "classification", "verdicts": classify(failing, candidate, base, base_tree)}


def gpu_steps(out: Path, revision: str) -> Iterator[dict]:
    """The GPU's state, the GPU tests one launch each under their manifest timeouts, then the benchmark, which keeps
    its record and one trace per case and side."""
    yield run_step(out, "nvidia-smi", ["nvidia-smi"], timeout=60)
    for script, arguments in GPU_TESTS:
        name = "-".join([Path(script).stem, *(argument.lstrip("-") for argument in arguments)])
        timeout = MANIFEST[str(Path(script).relative_to("tests/gpu"))].timeout
        step = run_step(out, name, ["torchrun", "--standalone", "--nproc_per_node=1", script, *arguments], timeout)
        step["verdict"] = gpu_test_verdict(out / step["log"], step["exit_code"])
        yield step
    record = out / "benchmark.json"
    command = [sys.executable, BENCHMARK, "--output", str(record), "--trace-dir", str(out / "traces")]
    step = run_step(out, "benchmark", [*command, "--revision", revision], timeout=3600)
    step["decision"] = json.loads(record.read_text()).get("decision") if record.exists() else None
    yield step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=("cpu", "gpu"))
    parser.add_argument("--out", type=Path, required=True, help="directory for the logs, reports and summary.json")
    parser.add_argument("--revision", default="", help="the tree's identity, recorded as given")
    parser.add_argument("--workers", type=int, default=16, help="pytest-xdist workers for the CPU tier and its reruns")
    parser.add_argument("--base-tree", type=Path, help="a checkout of the base commit, to classify CPU failures by")
    parser.add_argument(
        "--widen-port-range",
        action="store_true",
        help="move this container's ephemeral ports to Linux's default before the CPU tier; never on a shared host",
    )
    parser.add_argument("--targeted-only", action="store_true", help="run the targeted CPU tests, not the whole tier")
    parser.add_argument("--shard", help="i/N: run the i-th (0-based) of N pytest-shard slices of the whole CPU tier")
    args = parser.parse_args()
    if args.shard and (args.tier != "cpu" or args.targeted_only):
        parser.error("--shard slices the whole CPU tier: it takes the cpu tier without --targeted-only")
    args.out.mkdir(parents=True, exist_ok=True)

    summary = {"tier": args.tier, "revision": args.revision, "halo": verify_halo_from(REPO_ROOT), "steps": []}
    if args.tier == "gpu":
        summary["gpu"] = verify_idle_gpu()
        steps = gpu_steps(args.out, args.revision)
    else:
        if args.base_tree is not None:
            summary["base_halo"] = verify_halo_from(args.base_tree)
        steps = cpu_steps(
            args.out, args.workers, args.base_tree, args.widen_port_range, args.targeted_only, args.shard
        )
    for step in steps:
        summary["steps"].append(step)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    say(f"done: {args.out / 'summary.json'}")


if __name__ == "__main__":
    main()
