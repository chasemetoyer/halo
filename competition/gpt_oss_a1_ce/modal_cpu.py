"""CPU-only Modal gate runner for A1-3 Deferred BF16 Cross-Entropy (no GPU requested)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

_HERE = Path(__file__).resolve()
REPO_ROOT = _HERE.parents[2] if len(_HERE.parents) > 2 else Path("/workspace")
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"

app = modal.App("halo-oo-swarm-a1-ce-cpu")
image = (
    modal.Image.from_registry(IMAGE, add_python=None)
    .entrypoint([])
    .add_local_dir(
        REPO_ROOT,
        remote_path="/workspace",
        ignore=[".git", "**/__pycache__", ".pytest_cache", "artifacts", "wandb", "logs", "runs"],
    )
)


@app.function(image=image, cpu=8.0, memory=16384, timeout=900, retries=0)
def run_cpu_gate() -> str:
    env = {
        **os.environ,
        "PYTHONPATH": "/workspace",
        "PYTHONDONTWRITEBYTECODE": "1",
        "RUFF_CACHE_DIR": "/tmp/ruff",
    }
    targets = [
        "halo/kernels/deferred_cross_entropy.py",
        "halo/model_loading/liger/cross_entropy.py",
        "tests/cpu/kernels/test_deferred_cross_entropy.py",
        "tests/gpu/kernels/test_deferred_cross_entropy.py",
        "tests/gpu/manifest.py",
        "competition/gpt_oss_a1_ce/",
    ]
    cmds = [
        ["ruff", "check", "--no-cache", *targets],
        ["ruff", "format", "--check", *targets],
        [
            "python",
            "-m",
            "pytest",
            "-m",
            "cpu",
            "-n",
            "8",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/cpu/kernels/test_deferred_cross_entropy.py",
            "tests/cpu/model_loading/test_liger_patch_scoping.py",
            "tests/cpu/model_loading/test_liger_effective_config.py",
            "tests/cpu/model_loading/test_liger_upstream_delegation.py",
            "tests/cpu/model_loading/test_liger_head_transform.py",
            "tests/cpu/model_loading/test_liger_cpu_cross_entropy.py",
            "tests/cpu/conventions/test_gpu_harness_conventions.py",
            "tests/cpu/conventions/test_test_conventions.py",
            "tests/cpu/conventions/test_import_layering.py",
            "tests/cpu/conventions/test_module_docstring_length.py",
            "tests/cpu/conventions/test_mutable_module_state_names.py",
            "tests/cpu/conventions/test_module_names.py",
            "tests/cpu/conventions/test_package_inits.py",
            "tests/cpu/conventions/test_logger_form.py",
            "tests/cpu/conventions/test_defaults_read_their_owner.py",
        ],
    ]
    out_chunks = []
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd="/workspace", env=env, capture_output=True, text=True)
        chunk = f"$ {' '.join(cmd)}\n{proc.stdout}{proc.stderr}\nEXIT={proc.returncode}\n"
        out_chunks.append(chunk)
        sys.stdout.write(chunk)
        if proc.returncode != 0:
            raise RuntimeError(f"CPU gate failed ({proc.returncode}): {' '.join(cmd)}")
    return "".join(out_chunks)


@app.local_entrypoint()
def main(out_file: str = ""):
    log_text = run_cpu_gate.remote()
    if out_file:
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        Path(out_file).write_text(log_text)
    sys.stdout.write("CPU_GATE_PASSED\n")
