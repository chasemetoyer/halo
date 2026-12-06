"""Modal H200 runner for the A1-3 deferred cross-entropy d_logits difference diagnostic."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App("halo-oo-swarm-a1-deferred-ce-diag")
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
def run_diagnostic() -> dict[str, str]:
    env = {**os.environ, "PYTHONPATH": "/workspace", "PYTHONDONTWRITEBYTECODE": "1"}
    diag = subprocess.run(
        ["python", "competition/gpt_oss_a1_ce/diagnose_dlogits.py"],
        cwd="/workspace",
        env=env,
        capture_output=True,
        text=True,
    )
    sys.stdout.write("=== DIAGNOSTIC ===\n" + diag.stdout + diag.stderr)
    test = subprocess.run(
        ["pytest", "-p", "no:cacheprovider", "-v", "tests/gpu/kernels/test_deferred_cross_entropy.py"],
        cwd="/workspace",
        env=env,
        capture_output=True,
        text=True,
    )
    sys.stdout.write("=== UINT8 TEST ===\n" + test.stdout + test.stderr)
    return {"diagnostic": diag.stdout, "pytest": test.stdout, "pytest_returncode": str(test.returncode)}


@app.local_entrypoint()
def main(out_dir: str = ""):
    report = run_diagnostic.remote()
    target = Path(out_dir) if out_dir else Path("/tmp/a1-deferred-ce-diag")
    target.mkdir(parents=True, exist_ok=True)
    (target / "dlogits-diff.json").write_text(report["diagnostic"])
    (target / "pytest.txt").write_text(report["pytest"])
    sys.stdout.write(f"pytest returncode {report['pytest_returncode']}\n")
