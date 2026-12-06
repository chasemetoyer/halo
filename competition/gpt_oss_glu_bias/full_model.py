"""Full-model A/B of the expert-bias read on one GPU: the live-sinks LoRA recipe on the base tree and on the candidate,
same rows, seed and GPU. A probe launch shows every MoE layer of the candidate reading its frozen biases in the
activation; gradient launches save both trees' adapter gradients; timed launches under the reference kit's recorder
alternate the sides and the kit judges them. Every record lands in ``--out`` as it is made. Run from the candidate's
root: ``python -m competition.gpt_oss_glu_bias.full_model --base-tree DIR --out DIR``."""

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import HF_HUB_CACHE

from competition.gpt_oss_glu_bias.launches import run_logged, verify_halo_from, verify_host_room, verify_idle_gpu
from competition.gpt_oss_sinks.profile import (
    CONFIG,
    LOG_TAIL_LINES,
    MEASURED_STEPS,
    MIN_AVAILABLE_RAM_GB,
    MIN_FREE_DISK_GB,
    RECORDER,
    SFT_SCRIPT,
    TORCH_LOGS,
    WARMUP_STEPS,
    build_data,
    compile_flags,
    config_value,
    download_model,
    read_attention,
    render_config,
)
from scripts.benchmarks.reference.judging import MIN_REPEATS, judge_point
from scripts.benchmarks.reference.rows import CHECKS, Point

REPO_ROOT = Path(__file__).resolve().parents[2]
SIDES = ("base", "candidate")
LENGTHS = (2048, 8192)
REPEATS = 3
# The probe's and the gradient launches' steps: LoRA B starts at zero, so A's gradients are zero until step 2.
SHORT_STEPS = 3
PROBE = "competition.gpt_oss_glu_bias.probe"
# Run by path from the candidate, so the base tree needs no copy.
ADAPTER_GRADS = Path(__file__).resolve().parent / "adapter_grads.py"
LAUNCH_TIMEOUT_S = 900
# How the probe names a grouped expert FFN call whose gate and up biases the activation read.
READ_PATH = "read inside the activation"
# What a failed launch or its unreadable record raises: recorded, and the A/B goes on.
LAUNCH_ERRORS = (RuntimeError, OSError, KeyError, ValueError)


def say(message: str) -> None:
    print(f"[full-model] {message}", flush=True)  # noqa: T201 - stdout is what the run reports


def launch(name: str, command: list[str], tree: Path, work: Path, env: dict[str, str]) -> str:
    """Run one launch from ``tree`` on the idle GPU with its output in ``<name>.log``; returns that output, and raises
    with the log's tail when the launch fails or times out."""
    verify_idle_gpu()
    log = work / f"{name}.log"
    exit_code, seconds = run_logged(command, tree, log, LAUNCH_TIMEOUT_S, env={"TORCH_LOGS": TORCH_LOGS, **env})
    say(f"{name}: exit {exit_code} after {seconds:.0f} s")
    output = log.read_text(errors="replace")
    if exit_code != 0:
        tail = "\n".join(output.splitlines()[-LOG_TAIL_LINES:])
        raise RuntimeError(f"{name} exited {exit_code} (None: killed at {LAUNCH_TIMEOUT_S} s); its log ends:\n{tail}")
    return output


def probe_launch(tree: Path, config: Path, seq: int, work: Path) -> dict:
    """The probe's report of a short candidate launch: each step's grouped expert FFN calls by path and bias state,
    and the fused-GLU binaries after the first layer's warm-up and after every step."""
    command = [
        sys.executable,
        "-m",
        PROBE,
        SFT_SCRIPT,
        str(config),
        f"--max_length={seq}",
        f"--max_steps={SHORT_STEPS}",
        f"--output_dir={work / 'probe-run'}",
    ]
    output = launch("probe", command, tree, work, {})
    reports = [line.split(" PROBE ", 1)[1] for line in output.splitlines() if line.startswith("[probe] PROBE ")]
    if len(reports) != 1:
        raise RuntimeError(f"the probe printed {len(reports)} PROBE lines, not one")
    return json.loads(reports[0])


def probe_problems(report: dict, moe_layers: int) -> list[str]:
    """Why the probe's launch does not show the fast path on the whole model: a layer that never dispatched, a step
    with a call that gathered its biases or with fewer calls than layers, or a fused-GLU binary compiled after the
    first warm-up."""
    problems = []
    if report["moe_layers_dispatching"] != moe_layers:
        problems.append(f"{report['moe_layers_dispatching']} MoE layers dispatched; the model has {moe_layers}")
    if len(report["steps"]) != SHORT_STEPS:
        problems.append(f"the probe recorded {len(report['steps'])} steps of {SHORT_STEPS}")
    for step in report["steps"]:
        gathered = {key: count for key, count in step["dispatches"].items() if not key.startswith(READ_PATH)}
        if gathered:
            problems.append(f"step {step['step']} gathered: {gathered}")
        if (calls := sum(step["dispatches"].values())) < moe_layers:
            problems.append(f"step {step['step']} made {calls} expert FFN calls for {moe_layers} layers")
        if step["glu_binaries"] != report["glu_binaries_after_first_warmup"]:
            problems.append(
                f"step {step['step']} holds fused-GLU binaries {step['glu_binaries']}, the first warm-up left "
                f"{report['glu_binaries_after_first_warmup']}"
            )
    return problems


def gradient_launch(label: str, tree: Path, config: Path, seq: int, work: Path) -> Path:
    """A short launch from ``tree`` that saves each step's adapter gradients; returns their directory."""
    grads = work / f"grads-{label}-s{seq}"
    command = [
        sys.executable,
        str(ADAPTER_GRADS),
        SFT_SCRIPT,
        str(config),
        f"--max_length={seq}",
        f"--max_steps={SHORT_STEPS}",
        f"--output_dir={work / f'grads-run-{label}-s{seq}'}",
    ]
    launch(f"grads-{label}-s{seq}", command, tree, work, {"GRADS_OUT": str(grads)})
    return grads


def compare_gradients(reference: Path, other: Path) -> dict:
    """Per optimizer step, ``other``'s adapter gradients against ``reference``'s: the tensors bit-identical and the
    nonzero ones, the largest absolute difference, and the largest relative to the reference tensor's largest value."""
    steps = {}
    for reference_file in sorted(reference.glob("step-*.pt")):
        ours, theirs = torch.load(reference_file), torch.load(other / reference_file.name)
        if ours.keys() != theirs.keys():
            raise RuntimeError(f"{reference_file.name}: the two launches saved different parameters")
        diffs = {name: (theirs[name].float() - ours[name].float()).abs().max().item() for name in ours}
        scales = {name: ours[name].float().abs().max().item() for name in ours}
        steps[reference_file.stem] = {
            "tensors": len(ours),
            "nonzero_tensors": sum(scale > 0 for scale in scales.values()),
            "bit_identical_tensors": sum(torch.equal(ours[name], theirs[name]) for name in ours),
            "max_abs_diff": max(diffs.values()),
            "max_rel_diff": max((diffs[name] / scales[name] for name in ours if scales[name] > 0), default=0.0),
        }
    if len(steps) != SHORT_STEPS:
        raise RuntimeError(f"{reference} holds {len(steps)} saved steps of {SHORT_STEPS}")
    return steps


def bit_identical(comparison: dict) -> bool:
    return all(step["bit_identical_tensors"] == step["tensors"] for step in comparison.values())


def timed_launch(side: str, tree: Path, config: Path, seq: int, repeat: int, work: Path) -> dict:
    """The kit recorder's result of one launch, with its median warmed step, non-padding tokens/s at that step and
    the steps that compiled or ran slow."""
    name = f"timed-{side}-s{seq}-r{repeat}"
    result_file = work / f"{name}.json"
    steps = WARMUP_STEPS + MEASURED_STEPS
    command = [
        sys.executable,
        RECORDER,
        SFT_SCRIPT,
        str(config),
        f"--max_length={seq}",
        f"--max_steps={steps}",
        f"--output_dir={work / name}",
    ]
    output = launch(name, command, tree, work, {"REF_OUT": str(result_file)})
    recorded = json.loads(result_file.read_text())
    if recorded["num_steps"] != steps or recorded["measured_from_step"] != WARMUP_STEPS + 1:
        raise RuntimeError(
            f"{name}: the recorder measured from step {recorded['measured_from_step']} of {recorded['num_steps']}; "
            f"this A/B reads steps {WARMUP_STEPS + 1} to {steps}"
        )
    times, tokens = recorded["step_times_s"][WARMUP_STEPS:], recorded["tokens_per_step_list"][WARMUP_STEPS:]
    median = statistics.median(times)
    recorded |= {
        "side": side,
        "repeat": repeat,
        "launch_dir": str(work / name),
        "attention": read_attention(output),
        "median_step_s": median,
        "non_padding_tokens_per_s_at_median": tokens[times.index(median)] / median,
        **compile_flags(output, recorded["step_times_s"], WARMUP_STEPS + 1, name),
    }
    say(
        f"{name}: median warmed step {median:.4f} s, {recorded['tokens_per_second_per_gpu']:.1f} non-padding tok/s "
        f"over steps {WARMUP_STEPS + 1}-{steps}, peak {recorded['peak_mem_allocated_gib']:.2f} GiB allocated"
    )
    return recorded


def judge(seq: int, runs: dict[str, list[dict]]) -> dict:
    """The kit's verdict of one length, the candidate as its head, with the raw ratio of the medians beside the kit's
    speedup (exactly 1.0 within its noise margin), each side's median warmed step and whether every repeat of both
    sides logged the same losses and gradient norms to the bit. Unjudged with fewer than the kit's repeats a side."""
    measured = {side: len(runs[side]) for side in SIDES}
    if min(measured.values()) < MIN_REPEATS:
        return {"judged": False, "measured": measured, "why": f"the kit judges from {MIN_REPEATS} repeats a side"}
    verdict = judge_point(Point(seq, 1), runs["base"], runs["candidate"], CHECKS)
    every = [run for side in SIDES for run in runs[side]]
    steps = {side: statistics.median(run["median_step_s"] for run in runs[side]) for side in SIDES}
    return verdict | {
        "judged": True,
        "raw_rate_ratio": verdict["head_rate"] / verdict["base_rate"],
        **{f"{side}_median_step_s": step for side, step in steps.items()},
        **{f"{side}_peak_reserved_gib": max(run["peak_mem_reserved_gib"] for run in runs[side]) for side in SIDES},
        "identical_losses": len({tuple(run["losses"]) for run in every}) == 1,
        "identical_grad_norms": len({tuple(run["grad_norms"]) for run in every}) == 1,
        "compiling_read_steps": {run["launch_dir"]: run["compiling_read_steps"] for run in every},
    }


def report_lines(record: dict) -> list[str]:
    """The A/B in plain lines: the probe, the adapter gradients, each length's verdict and every failed launch."""
    probe = record.get("probe", {})
    if probe.get("problems") == [] and "error" not in probe:
        lines = [f"probe: every one of {probe['moe_layers']} MoE layers read its frozen biases in the activation"]
    else:
        lines = [f"probe FAILED: {probe.get('error') or probe.get('problems') or 'it did not run'}"]
    for seq, comparison in record.get("gradients", {}).items():
        for pair, steps in comparison.items():
            for step, result in steps.items():
                lines.append(
                    f"seq {seq} adapter gradients, {pair}, {step}: {result['bit_identical_tensors']} of "
                    f"{result['tensors']} tensors bit-identical ({result['nonzero_tensors']} nonzero), max abs diff "
                    f"{result['max_abs_diff']:.3g}, max rel diff {result['max_rel_diff']:.3g}"
                )
    for seq, verdict in record.get("verdicts", {}).items():
        if not verdict["judged"]:
            lines.append(f"seq {seq}: NOT JUDGED, {verdict['measured']} launches measured; {verdict['why']}")
            continue
        checks = ", ".join(
            f"{name} {'pass' if check['pass'] else 'FAIL'}" for name, check in verdict["checks"].items()
        )
        repeats = {side: [round(rate, 1) for rate in verdict[f"{side}_repeats"]] for side in ("head", "base")}
        lines.append(
            f"seq {seq}: kit speedup {verdict['speedup']:.4f} (1.0 within its {verdict['noise_margin']:.2%} margin); "
            f"raw candidate/base median non-padding tok/s {verdict['raw_rate_ratio']:.4f}, "
            f"{verdict['head_rate']:.1f} / {verdict['base_rate']:.1f} of repeats {repeats['head']} / {repeats['base']}; "
            f"median warmed step {verdict['candidate_median_step_s']:.4f} / {verdict['base_median_step_s']:.4f} s; "
            f"peak allocated {verdict['head_peak_allocated_gib']:.2f} / {verdict['base_peak_allocated_gib']:.2f} GiB; "
            f"{checks}; losses identical {verdict['identical_losses']}, "
            f"grad norms identical {verdict['identical_grad_norms']}"
        )
    lines += [f"FAILED {failure['launch']}: {failure['error'].splitlines()[0]}" for failure in record["failures"]]
    return lines


def main() -> int:
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-tree", type=Path, required=True, help="a checkout of the base commit")
    parser.add_argument("--out", type=Path, required=True, help="directory for full_model.json and the timed records")
    parser.add_argument("--root", type=Path, help="scratch directory (default: $HALO_DATA_ROOT or the temp directory)")
    parser.add_argument("--seq", type=int, nargs="+", default=list(LENGTHS))
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument("--revision", default="", help="the trees' identity, recorded as given")
    args = parser.parse_args()
    trees = {"base": args.base_tree.resolve(), "candidate": REPO_ROOT}
    root = (args.root or Path(os.environ.get("HALO_DATA_ROOT") or tempfile.gettempdir())) / "glu-bias-full-model"
    work = root / time.strftime("run-%Y%m%dT%H%M%S")
    for directory in (args.out, work, Path(HF_HUB_CACHE)):
        directory.mkdir(parents=True, exist_ok=True)
    record: dict = {"revision": args.revision, "trees": {side: str(tree) for side, tree in trees.items()}}

    def save() -> None:
        (args.out / "full_model.json").write_text(json.dumps(record, indent=1))

    record["preflight"] = {
        "gpu": verify_idle_gpu(),
        **verify_host_room([work, Path(HF_HUB_CACHE)], MIN_FREE_DISK_GB, MIN_AVAILABLE_RAM_GB),
        "halo": {side: verify_halo_from(tree) for side, tree in trees.items()},
    }
    say("PREFLIGHT " + json.dumps(record["preflight"]))
    config_text = CONFIG.read_text()
    download_model(config_text)
    repo, revision = config_value(config_text, "model_name_or_path"), config_value(config_text, "model_revision")
    moe_layers = json.loads(Path(hf_hub_download(repo, "config.json", revision=revision)).read_text())[
        "num_hidden_layers"
    ]
    lengths = sorted(args.seq)
    datasets = build_data(root, lengths, work)
    configs = {seq: render_config(config_text, datasets[seq], work / f"s{seq}.yaml") for seq in lengths}
    record["data"] = {str(seq): dataset for seq, dataset in datasets.items()}
    save()

    record["failures"] = []

    def fail(launch_name: str, error: Exception) -> None:
        record["failures"].append({"launch": launch_name, "error": str(error)})
        save()
        say(f"FAILED {launch_name}: {error}")

    probe_seq = max(lengths)
    record["probe"] = {"seq": probe_seq, "moe_layers": moe_layers}
    try:
        report = probe_launch(trees["candidate"], configs[probe_seq], probe_seq, work)
        record["probe"] |= {"problems": probe_problems(report, moe_layers), "report": report}
    except LAUNCH_ERRORS as error:
        record["probe"]["error"] = str(error)
        fail("probe", error)
    save()
    # Loud, and not fatal: the timing still shows what the candidate tree does.
    say(report_lines(record)[0])

    record["gradients"] = {}
    for seq in lengths:
        try:
            saved = {side: gradient_launch(side, trees[side], configs[seq], seq, work) for side in SIDES}
            comparison = {"candidate vs base": compare_gradients(saved["base"], saved["candidate"])}
            if not bit_identical(comparison["candidate vs base"]):
                # How far two launches of one tree land apart, beside which the A/B's difference reads.
                again = gradient_launch("base-again", trees["base"], configs[seq], seq, work)
                comparison["base vs base"] = compare_gradients(saved["base"], again)
        except LAUNCH_ERRORS as error:
            fail(f"gradients at {seq}", error)
            continue
        record["gradients"][str(seq)] = comparison
        save()

    # Each length's sides alternate which goes first, from repeat to repeat and from one length to the next.
    runs = {seq: {side: [] for side in SIDES} for seq in lengths}
    timed_dir = args.out / "timed"
    timed_dir.mkdir(exist_ok=True)
    for repeat in range(1, args.repeats + 1):
        for index, seq in enumerate(lengths):
            for side in SIDES if (repeat + index) % 2 else SIDES[::-1]:
                try:
                    run = timed_launch(side, trees[side], configs[seq], seq, repeat, work)
                except LAUNCH_ERRORS as error:
                    fail(f"timed {side} at {seq}, repeat {repeat}", error)
                    continue
                runs[seq][side].append(run)
                (timed_dir / f"{side}-s{seq}-r{repeat}.json").write_text(json.dumps(run, indent=1))

    record["verdicts"] = {}
    for seq in lengths:
        try:
            record["verdicts"][str(seq)] = judge(seq, runs[seq])
        except LAUNCH_ERRORS as error:
            measured = {side: len(runs[seq][side]) for side in SIDES}
            record["verdicts"][str(seq)] = {"judged": False, "measured": measured, "why": str(error)}
    record["driver_s"] = round(time.monotonic() - started)
    save()
    lines = report_lines(record)
    (args.out / "report.txt").write_text("\n".join(lines) + "\n")
    for line in lines:
        say(line)
    say(f"done in {record['driver_s']} s: {args.out / 'full_model.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
