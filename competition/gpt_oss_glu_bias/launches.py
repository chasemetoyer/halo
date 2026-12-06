"""How the expert-bias runs launch their children and what they check first: each tree's child environment, a logged
launch killed with its whole process group past its timeout, which Halo a child imports, the GPU, and the host's room."""

import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

# GPU memory another process may already hold before a run refuses to measure on the card.
MAX_BUSY_GPU_MIB = 1024


def tree_env(tree: Path) -> dict[str, str]:
    """A child's environment: ``tree``'s ``halo``, ``tests`` and ``scripts`` first on the path, ahead of the image's
    copy, and unbuffered output."""
    return {**os.environ, "PYTHONPATH": str(tree), "PYTHONUNBUFFERED": "1"}


def run_logged(
    command: Sequence[str], tree: Path, log: Path, timeout: float, env: Mapping[str, str] | None = None
) -> tuple[int | None, float]:
    """Run ``command`` from ``tree`` in its environment with the output in ``log``; returns the exit code and seconds.
    A child past ``timeout`` is killed with its whole process group, ``torchrun``'s workers included, and returns
    exit code None."""
    started = time.monotonic()
    with log.open("w") as sink:
        process = subprocess.Popen(
            command,
            cwd=tree,
            env={**tree_env(tree), **(env or {})},
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            exit_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            exit_code = None
    return exit_code, time.monotonic() - started


def verify_halo_from(tree: Path) -> str:
    """The ``halo`` package a child launched from ``tree`` imports; raises unless it is ``tree``'s own."""
    location = (
        subprocess.run(
            [sys.executable, "-c", "import halo; print(halo.__file__)"],
            cwd=tree,
            env=tree_env(tree),
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()[-1]
    )
    if not Path(location).resolve().is_relative_to(tree.resolve()):
        raise SystemExit(f"children import Halo from {location}, not from the tree at {tree}")
    return location


def verify_idle_gpu() -> str:
    """The GPU's name; raises unless exactly one GPU is visible and no other process holds its memory."""
    rows = (
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
        .splitlines()
    )
    if len(rows) != 1:
        raise SystemExit(f"this run measures on exactly one GPU and sees {len(rows)}: {rows}")
    name, used_mib = (field.strip() for field in rows[0].split(","))
    if int(used_mib) > MAX_BUSY_GPU_MIB:
        raise SystemExit(f"the GPU already holds {used_mib} MiB: another process is on it")
    return name


def verify_host_room(paths: Sequence[Path], min_free_disk_gb: float, min_available_ram_gb: float) -> dict:
    """The smallest free disk under ``paths`` and the available host RAM; raises when either is under its floor."""
    free_gb = min(shutil.disk_usage(path).free / 1e9 for path in paths)
    meminfo = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    ram_gb = int(meminfo["MemAvailable"].split()[0]) * 1024 / 1e9
    if free_gb < min_free_disk_gb:
        raise SystemExit(f"{free_gb:.0f} GB free under {list(paths)}, under {min_free_disk_gb}")
    if ram_gb < min_available_ram_gb:
        raise SystemExit(f"{ram_gb:.0f} GB of host RAM available, under {min_available_ram_gb}")
    return {"free_disk_gb": round(free_gb), "available_ram_gb": round(ram_gb)}
