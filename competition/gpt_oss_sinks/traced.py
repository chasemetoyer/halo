"""Run a stock Halo training script with its torch profiler recording kernels, CPU ops and Python stacks but no memory
events: those and the memory-timeline export cost minutes on a 20B step and feed no number this profile reports.

Usage, from the tree being profiled: ``python -m competition.gpt_oss_sinks.traced <script> <config.yaml> [args]``.
"""

import functools
import runpy
import sys
from pathlib import Path

# The profiled tree is the working directory, as for the reference kit's recorder.
sys.path.insert(0, str(Path.cwd()))

from halo.callbacks.torch_profiler import TorchProfilerCallback  # noqa: E402


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("usage: traced.py <training script, relative to the tree> <config.yaml> [halo args]")
    original = TorchProfilerCallback.__init__

    @functools.wraps(original)
    def init(self, *args, **kwargs):
        original(self, *args, **{**kwargs, "profile_memory": False, "export_memory_timeline": False})

    TorchProfilerCallback.__init__ = init
    sys.argv = [str(Path.cwd() / sys.argv[1]), *sys.argv[2:]]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
