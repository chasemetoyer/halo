"""Build the reference kit's fixed SFT rows for one GPU at batch 1: the kit's own builder (`data.py`) run on a copy of
row gpt-oss-20b-sft-par-ep1 with one rank, the given lengths and one row per step, under a root of its own, so no kit
file or kit directory changes. Prints one ``BUILT {json}`` line per length: the dataset directory and its sha256."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.reference.canonical import HALO_DIR  # noqa: E402
from scripts.benchmarks.reference.data import build_row  # noqa: E402
from scripts.benchmarks.reference.rows import data_dir, load_rows  # noqa: E402

KIT_ROW = "gpt-oss-20b-sft-par-ep1"
ROW_ID = "gpt-oss-20b-sft-live-sinks-1gpu"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="an existing directory on a large volume")
    parser.add_argument("--seq", type=int, nargs="+", required=True)
    parser.add_argument("--steps", type=int, required=True, help="rows per length: one per optimizer step at batch 1")
    args = parser.parse_args(argv)
    row = {
        **load_rows()[KIT_ROW],
        "id": ROW_ID,
        "nproc": 1,
        "steps": args.steps,
        "points": [{"seq": seq, "batch": 1} for seq in args.seq],
    }
    for seq, sha256 in build_row(row, args.root, args.seq).items():
        dataset = data_dir(args.root, ROW_ID, seq) / HALO_DIR
        print("BUILT " + json.dumps({"seq": seq, "dataset": str(dataset), "sha256": sha256}), flush=True)  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
