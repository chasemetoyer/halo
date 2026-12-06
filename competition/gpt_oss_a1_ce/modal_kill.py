"""Modal H200 runner for the A1-3 Deferred BF16 Cross-Entropy kill test (bit-identity + paired bench)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App("halo-oo-swarm-a1-deferred-ce")
image = (
    modal.Image.from_registry(IMAGE, add_python=None)
    .entrypoint([])
    .add_local_dir(
        REPO_ROOT,
        remote_path="/workspace",
        ignore=[
            ".git",
            "**/__pycache__",
            ".pytest_cache",
            "artifacts",
            "wandb",
            "logs",
            "runs",
        ],
    )
)


@app.function(
    image=image,
    gpu="H200",
    timeout=600,
    retries=0,
)
def run_kill_test() -> dict[str, str]:
    env = {
        **os.environ,
        "PYTHONPATH": "/workspace",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    test_cmd = ["pytest", "-p", "no:cacheprovider", "-v", "tests/gpu/kernels/test_deferred_cross_entropy.py"]
    bench_cmd = ["python", "competition/gpt_oss_a1_ce/bench_deferred_ce.py"]

    test_proc = subprocess.run(test_cmd, cwd="/workspace", env=env, capture_output=True, text=True)
    sys.stdout.write("=== UNIT TEST STDOUT ===\n" + test_proc.stdout)
    if test_proc.stderr:
        sys.stdout.write("=== UNIT TEST STDERR ===\n" + test_proc.stderr)
    if test_proc.returncode != 0:
        raise RuntimeError(f"tests/gpu/kernels/test_deferred_cross_entropy.py failed ({test_proc.returncode})")

    bench_proc = subprocess.run(bench_cmd, cwd="/workspace", env=env, capture_output=True, text=True)
    sys.stdout.write("=== BENCH STDOUT ===\n" + bench_proc.stdout)
    if bench_proc.stderr:
        sys.stdout.write("=== BENCH STDERR ===\n" + bench_proc.stderr)
    if bench_proc.returncode != 0:
        raise RuntimeError(f"bench_deferred_ce.py failed ({bench_proc.returncode})")

    return {
        "pytest_stdout": test_proc.stdout,
        "bench_json": Path("/tmp/deferred-ce.json").read_text(),
    }


@app.local_entrypoint()
def main(out_dir: str = ""):
    res = run_kill_test.remote()
    target = Path(out_dir) if out_dir else Path("/tmp/a1-deferred-ce")
    target.mkdir(parents=True, exist_ok=True)
    (target / "pytest.txt").write_text(res["pytest_stdout"])
    (target / "deferred-ce.json").write_text(res["bench_json"])
    sys.stdout.write(f"Saved outputs to {target}\n{res['bench_json']}")
