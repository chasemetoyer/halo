"""Runs the gpt-oss expert-bias checks and the full-model A/B on Modal in Halo's pinned Hopper image: the CPU tier, or
its targeted tests alone (``cpu-targeted``), on a 16-core container, the GPU tier and the full-model A/B each on one
H200, side by side. The tree under test is this worktree as a commit of it would hold it; the base is ``--base`` as git
archives it. Both go to the ``halo-glu-bias`` Volume beside everything each tier writes under ``/runs/<run>``.

    modal run --detach competition/gpt_oss_glu_bias/modal_app.py --tiers cpu,gpu,full-model --base <commit>
"""

import datetime
import io
import json
import os
import subprocess
import tarfile
import tempfile
from pathlib import Path

import modal

IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VOLUME_NAME = "halo-glu-bias"
VOLUME_ROOT = "/mnt/glu"
# Unpacked on the container's own disk: the tests write caches beside the tree, and git wants a writable checkout.
RUN_TREE, BASE_TREE = "/tmp/halo-run", "/tmp/halo-base"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
# Hard caps per container: past them Modal stops the container and its bill.
CPU_TIER_TIMEOUT_S, GPU_TIER_TIMEOUT_S, FULL_MODEL_TIMEOUT_S = 225 * 60, 90 * 60, 150 * 60
# One xdist worker per core: the whole CPU tier is 2.3 to over 3 hours of pytest on 16, which --cpu-shards splits.
# Modal accepted 32- and 64-core requests but placed neither.
CPU_TIER_CORES = 16
# Tiers that read the base tree: the CPU tiers classify their failures by it, the A/B measures it.
NEEDS_BASE = {"cpu", "cpu-targeted", "full-model"}

app = modal.App("halo-gpt-oss-glu-bias")
# The image's NGC entrypoint script has nothing to do under Modal.
image = modal.Image.from_registry(IMAGE).entrypoint([])
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)
hub_secret = modal.Secret.from_name("huggingface-secret")


def say(message: str) -> None:
    print(f"[modal] {message}", flush=True)  # noqa: T201 - stdout is what the run reports


def git(*arguments: str, cwd: Path | str = REPO_ROOT, env: dict[str, str] | None = None) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=cwd, env=env, capture_output=True, text=True, check=True
    ).stdout.strip()


def worktree_tree() -> str:
    """The git tree a commit of the worktree would record, built in a scratch index so the real one stays untouched."""
    with tempfile.TemporaryDirectory() as scratch:
        env = {**os.environ, "GIT_INDEX_FILE": str(Path(scratch) / "index")}
        git("read-tree", "HEAD", env=env)
        git("add", "-A", env=env)
        return git("write-tree", env=env)


def worktree_archive() -> bytes:
    """A gzipped tar of the files that tree holds, tracked and untracked alike, with symlinks kept as links."""
    names = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in filter(None, names):
            path = REPO_ROOT / name
            # A tracked file deleted in the worktree is out of the tree too.
            if path.is_symlink() or path.exists():
                archive.add(path, arcname=name, recursive=False)
    return buffer.getvalue()


def commit_archive(commit: str) -> bytes:
    """A gzipped tar of ``commit``'s files, as git archives them."""
    return subprocess.run(
        ["git", "archive", "--format=tar.gz", commit], cwd=REPO_ROOT, capture_output=True, check=True
    ).stdout


def stage_tree(run: str, archive: str, destination: str) -> str:
    """Unpack one of the run's archives into a checkout committed once, so the tests that read git see one clean tree;
    returns the commit's tree hash, which equals the source's when the archive is faithful."""
    with tarfile.open(f"{VOLUME_ROOT}/runs/{run}/{archive}") as unpacked:
        unpacked.extractall(destination, filter="data")
    identity = ("-c", "user.name=snapshot", "-c", "user.email=snapshot@localhost")
    git("init", "-q", "-b", "main", cwd=destination)
    git("add", "-A", "--force", cwd=destination)
    git(*identity, "commit", "-q", "-m", f"snapshot {run}", cwd=destination)
    return git("rev-parse", "HEAD^{tree}", cwd=destination)


def run_module(module: str, arguments: list[str], out: str, env: dict[str, str]) -> None:
    """Run ``module`` from the staged tree, its Halo first on the path, then commit everything under ``out``."""
    command = ["python", "-m", module, *arguments, "--out", out]
    subprocess.run(command, cwd=RUN_TREE, env={**os.environ, "PYTHONPATH": RUN_TREE, **env}, check=False)
    volume.commit()


def read_json(path: Path, missing: str) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"error": missing}


@app.function(
    image=image,
    cpu=CPU_TIER_CORES,
    memory=64 * 1024,
    volumes={VOLUME_ROOT: volume},
    secrets=[hub_secret],
    timeout=CPU_TIER_TIMEOUT_S,
)
def cpu_tier(run: str, revision: str, targeted_only: bool = False, shard: str = "") -> dict:
    staged = {"staged_tree": stage_tree(run, "tree.tar.gz", RUN_TREE)}
    staged["staged_base_tree"] = stage_tree(run, "base.tar.gz", BASE_TREE)
    out = f"{VOLUME_ROOT}/runs/{run}/{'cpu-targeted' if targeted_only else 'cpu'}"
    out += f"/shard-{shard.replace('/', '-of-')}" if shard else ""
    # Modal's sandbox starts the ephemeral ports at 16000, under the floor of Halo's test-port pool.
    arguments = ["cpu", "--revision", revision, "--base-tree", BASE_TREE, "--widen-port-range"]
    arguments += ["--workers", str(CPU_TIER_CORES), *(["--targeted-only"] if targeted_only else [])]
    arguments += ["--shard", shard] if shard else []
    # The Hub seed stays on the container's disk, where the CPU tier reads it without the Volume's file locking.
    run_module("competition.gpt_oss_glu_bias.checks", arguments, out, {"HF_HOME": "/tmp/hf"})
    return staged | read_json(Path(out, "summary.json"), "the checks wrote no summary")


@app.function(
    image=image, gpu="H200", cpu=8, memory=64 * 1024, volumes={VOLUME_ROOT: volume}, timeout=GPU_TIER_TIMEOUT_S
)
def gpu_tier(run: str, revision: str) -> dict:
    staged = {"staged_tree": stage_tree(run, "tree.tar.gz", RUN_TREE)}
    out = f"{VOLUME_ROOT}/runs/{run}/gpu"
    run_module("competition.gpt_oss_glu_bias.checks", ["gpu", "--revision", revision], out, {})
    return staged | read_json(Path(out, "summary.json"), "the checks wrote no summary")


@app.function(
    image=image,
    gpu="H200",
    cpu=16,
    memory=128 * 1024,
    volumes={VOLUME_ROOT: volume},
    secrets=[hub_secret],
    timeout=FULL_MODEL_TIMEOUT_S,
)
def full_model_tier(run: str, revision: str, driver_args: list[str]) -> dict:
    staged = {"staged_tree": stage_tree(run, "tree.tar.gz", RUN_TREE)}
    staged["staged_base_tree"] = stage_tree(run, "base.tar.gz", BASE_TREE)
    out = f"{VOLUME_ROOT}/runs/{run}/full-model"
    arguments = ["--base-tree", BASE_TREE, "--revision", revision, *driver_args]
    # The checkpoint (about 42 GB) goes to the container's disk, clear of the Volume's file locking; the driver's
    # preflight refuses a disk without room for it.
    env = {"HF_HOME": "/tmp/hf", "HALO_DATA_ROOT": "/tmp/halo-data"}
    run_module("competition.gpt_oss_glu_bias.full_model", arguments, out, env)
    report = Path(out, "report.txt")
    lines = report.read_text().splitlines() if report.exists() else ["the A/B wrote no report; read its logs"]
    return staged | {"lines": lines}


# Each tier's function and the fixed arguments it takes beyond the run and the revision; the full-model tier also takes
# the A/B driver's arguments that main builds from --seq and --repeats.
TIERS = {
    "cpu": (cpu_tier, {}),
    "cpu-targeted": (cpu_tier, {"targeted_only": True}),
    "gpu": (gpu_tier, {}),
    "full-model": (full_model_tier, {}),
}


def describe(step: dict) -> str:
    """One line per step: its exit code and time, and the verdict it carries."""
    if step["name"] == "classification":
        return "classification: " + "; ".join(
            f"{kind}: {len(tests)} {tests[:5]}" for kind, tests in step["verdicts"].items()
        )
    if step["name"] == "port-range":
        return f"port range {step['before']} -> {step['after']}" + (f" ({step['error']})" if "error" in step else "")
    line = f"{step['name']}: exit {step['exit_code']} in {step['seconds']} s"
    if junit := step.get("junit"):
        line += f"; {junit['passed']} passed, {junit['failed']} failed, {junit['error']} errors, {junit['skipped']} skipped"
    if targeted := step.get("targeted"):
        line += f"; targeted: {targeted['passed']} passed, {targeted['failed'] + targeted['error']} failing"
    if verdict := step.get("verdict"):
        line += f"; {verdict['status']}"
    if decision := step.get("decision"):
        line += f"; {decision['verdict']}"
    return line


@app.local_entrypoint()
def main(tiers: str = "cpu,gpu", base: str = "", seq: str = "", repeats: str = "", cpu_shards: int = 1) -> None:
    """``--seq`` (comma-separated lengths) and ``--repeats`` (timed launches a side) set the full-model A/B, each the
    driver's default when omitted; ``--repeats 0`` runs only its probe and adapter-gradient launches. ``--cpu-shards N``
    splits the whole CPU tier over N containers, each classifying its own failures, so a preemption restarts one slice
    rather than the whole tier."""
    chosen = tiers.split(",")
    if NEEDS_BASE & set(chosen) and not base:
        raise SystemExit(f"tiers {sorted(NEEDS_BASE & set(chosen))} read the base tree: pass --base <commit>")
    driver_args = [*(["--seq", *seq.split(",")] if seq else []), *(["--repeats", repeats] if repeats else [])]
    if driver_args and "full-model" not in chosen:
        raise SystemExit("--seq and --repeats set the full-model A/B: add full-model to --tiers")
    if cpu_shards < 1 or (cpu_shards > 1 and "cpu" not in chosen):
        raise SystemExit("--cpu-shards N splits the whole CPU tier: pass N >= 1 and add cpu to --tiers")
    commit, tree = git("rev-parse", "HEAD"), worktree_tree()
    run = f"{datetime.datetime.now(datetime.UTC):%Y%m%dT%H%M%SZ}-{tree[:8]}"
    revision = f"candidate: commit {commit} plus the worktree, tree {tree}"
    base_tree = ""
    with volume.batch_upload() as upload:
        upload.put_file(io.BytesIO(worktree_archive()), f"/runs/{run}/tree.tar.gz")
        if base:
            base_commit, base_tree = git("rev-parse", base), git("rev-parse", f"{base}^{{tree}}")
            upload.put_file(io.BytesIO(commit_archive(base_commit)), f"/runs/{run}/base.tar.gz")
            revision += f"; base: commit {base_commit}, tree {base_tree}"
    say(f"run {run}: {revision}")
    # One call per tier, or per shard of the whole CPU tier, each named as its summary lines are.
    shards = {"cpu": [f"{index}/{cpu_shards}" for index in range(cpu_shards)]} if cpu_shards > 1 else {}
    options = {"full-model": {"driver_args": driver_args}}
    calls = {}
    for tier in chosen:
        function, fixed = TIERS[tier]
        for shard in shards.get(tier, [""]):
            name, extra = (f"{tier}[{shard}]", {"shard": shard}) if shard else (tier, options.get(tier, {}))
            calls[name] = function.spawn(run, revision, **fixed, **extra)
    for tier, call in calls.items():
        summary = call.get()
        for key, expected in (("staged_tree", tree), ("staged_base_tree", base_tree)):
            if key in summary and summary[key] != expected:
                say(f"{tier}: {key} {summary[key]} is not the source's {expected}")
        for step in summary.get("steps", []):
            say(f"{tier} {describe(step)}")
        for line in summary.get("lines", []):
            say(f"{tier} {line}")
        if "error" in summary:
            say(f"{tier}: {summary['error']}")
    say(f"fetch it all: modal volume get {VOLUME_NAME} /runs/{run} <local dir>")
