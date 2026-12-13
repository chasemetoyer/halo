"""Submits the final 12-point A/B (base 2ffbfc15 vs head 022ab9d8) as one Hugging Face Jobs H200 job.

Stages the pinned tree exports, run.sh, final_matrix.py and job.sh in a read-only volume, mounts the output bucket
read-write at /out and runs job.sh in Halo's pinned Hopper image. Without --submit it only prints the resolved job
(hf jobs run --dry-run). With --submit it first refuses while any halo-oo-swarm- H200 job is live or a job of the same
name exists, and logs the attempt beside the swarm's earlier ones.

    python3 hf_final_12.py            # dry run, free
    python3 hf_final_12.py --submit   # one H200, timeout 240 min, worst case $20.00
"""

import argparse
import datetime
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
HF = ["uvx", "--from", "huggingface_hub>=1.8.0", "hf"]
NAME = "halo-oo-swarm-final-12"
BUCKET = "cjm249/halo-oo-swarm-out"
FLAVOR = "h200"
USD_PER_HOUR = 5.00
TIMEOUT_MIN = 240
# The driver stops starting launches 15 minutes before the job timeout: image pull, setup and the final export.
DRIVER_SECONDS = (TIMEOUT_MIN - 15) * 60
CHILD_SECONDS = 600
ATTEMPTS_LOG = HERE.parent.parent / "attempts.jsonl"
TERMINAL = {"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "TIMEOUT", "DELETED"}
# Staged name -> (local file, sha256).
STAGED = {
    "base.tar.gz": ("base-2ffbfc15.tar.gz", "888863b5b1aa34229d10e93b28fb41b0a639f592e989063f33e1c2404989daa8"),
    "head.tar.gz": ("head-022ab9d8.tar.gz", "49580c68b3a995c5011e7f52d0f4a4a496924f1dfca6a9eed48d931d905442ba"),
    "run.sh": ("run.sh", "fc70cee5ae05cc7cc874e32716458795a79617810445aeca1916282e6b7d5c05"),
    "final_matrix.py": ("final_matrix.py", "fbfa414b7a2725bb0d70ade186be7458e88a71bcaf045bd4b9607d8fc81d2b63"),
    "job.sh": ("job.sh", None),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hf(*arguments: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run([*HF, *arguments], capture_output=True, text=True, check=check)


def record_attempt(**fields: object) -> None:
    stamp = f"{datetime.datetime.now(datetime.UTC):%Y%m%dT%H%M%SZ}"
    with ATTEMPTS_LOG.open("a") as log:
        log.write(json.dumps({"provider": "hf", "at_utc": stamp, **fields}) + "\n")


def verify_nothing_live() -> None:
    jobs = json.loads(hf("jobs", "ps", "--all", "--limit", "0", "--format", "json").stdout or "[]")
    blocking = [
        (job["id"], job.get("name"), job["status"])
        for job in jobs
        if (job.get("name") or "").startswith("halo-oo-swarm-")
        and (job.get("name") == NAME or (job["flavor"].startswith("h200") and job["status"] not in TERMINAL))
    ]
    if blocking:
        raise SystemExit(f"refusing to submit: {blocking}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--submit", action="store_true", help="submit the job; without it, a dry run")
    args = parser.parse_args()
    sums = {}
    for name, (local, expected) in STAGED.items():
        actual = sha256(HERE / local)
        if expected is not None and actual != expected:
            raise SystemExit(f"{local}: sha256 {actual}, pinned {expected}")
        sums[name] = actual
    if args.submit:
        verify_nothing_live()
    worst = TIMEOUT_MIN / 60 * USD_PER_HOUR
    with tempfile.TemporaryDirectory() as scratch:
        stage = Path(scratch)
        for name, (local, _) in STAGED.items():
            shutil.copyfile(HERE / local, stage / name)
        (stage / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for name, digest in sums.items()))
        job = [
            "jobs", "run", "--flavor", FLAVOR, "--timeout", f"{TIMEOUT_MIN}m", "--name", NAME, "--detach",
            "-s", "HF_TOKEN", "-v", f"{stage}:/stage:ro", "-v", f"hf://buckets/{BUCKET}:/out:rw",
            *([] if args.submit else ["--dry-run"]),
            IMAGE, "bash", "/stage/job.sh", str(DRIVER_SECONDS), str(CHILD_SECONDS),
        ]  # fmt: skip
        print(f"[final-12] {NAME}: {FLAVOR} ${USD_PER_HOUR:.2f}/h, timeout {TIMEOUT_MIN} min, worst case ${worst:.2f}")
        print(f"[final-12] staged sha256: {json.dumps(sums)}")
        if args.submit:
            record_attempt(event="scheduled", name=NAME, flavor=FLAVOR, timeout_min=TIMEOUT_MIN, staged=sums)
        result = hf(*job, check=False)
    if args.submit:
        lines = (result.stdout.strip() or result.stderr.strip()).splitlines()
        record_attempt(event="submitted" if result.returncode == 0 else "submit-failed", name=NAME, output=lines[-3:])
    print(result.stdout, end="")
    print(result.stderr, end="")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
