"""Run a stock Halo training script with a probe on gpt-oss's expert-bias path and print one ``PROBE {json}`` line:
how the grouped expert FFN calls of each optimizer step dispatched (biases read inside the activation, or gathered),
with the biases' state at each call, and the fused-GLU binaries compiled after the first layer's warm-up and after
every step.

Usage, from the tree being probed: ``python -m competition.gpt_oss_glu_bias.probe <script> <config.yaml> [args]``."""

import functools
import json
import runpy
import sys
from collections import Counter
from pathlib import Path

import torch
import transformers

# The probed tree is the working directory, as for the reference kit's recorder.
sys.path.insert(0, str(Path.cwd()))

from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer  # noqa: E402
from halo.kernels import fused_glu  # noqa: E402

GLU_KERNELS = {"forward": fused_glu._glu_fwd_kernel, "backward": fused_glu._glu_bwd_kernel}


def say(message: str) -> None:
    print(f"[probe] {message}", flush=True)  # noqa: T201 - stdout is what the run reports


def glu_binaries() -> dict[str, int]:
    """Binaries each fused-GLU kernel holds on the current device, after the device finishes its queued work."""
    torch.cuda.synchronize()
    device = torch.cuda.current_device()
    return {name: len(kernel.device_caches[device][0]) for name, kernel in GLU_KERNELS.items()}


def bias_state(bias: torch.Tensor | None) -> str:
    if bias is None:
        return "absent"
    return f"{'trainable' if bias.requires_grad else 'frozen'} {str(bias.dtype).removeprefix('torch.')}"


class Probe:
    """What the run's gpt-oss MoE layers did: dispatches tallied between optimizer steps, the warm-up's apart."""

    def __init__(self):
        self.dispatches: Counter[str] = Counter()
        self.warmup_dispatches: Counter[str] = Counter()
        self.layers: set[int] = set()
        self.in_warmup = False
        self.after_first_warmup: dict[str, int] | None = None
        self.steps: list[dict] = []

    def record_dispatch(self, layer, reads: bool, gate_bias, up_bias, dtype: torch.dtype) -> None:
        path = "read inside the activation" if reads else "gathered and added"
        key = f"{path}: gate bias {bias_state(gate_bias)}, up bias {bias_state(up_bias)}, compute {dtype}"
        (self.warmup_dispatches if self.in_warmup else self.dispatches)[key] += 1
        self.layers.add(id(layer))

    def record_step(self, step: int) -> None:
        self.steps.append({"step": step, "dispatches": dict(self.dispatches), "glu_binaries": glu_binaries()})
        self.dispatches.clear()

    def report(self) -> dict:
        return {
            "moe_layers_dispatching": len(self.layers),
            "warmup_dispatches": dict(self.warmup_dispatches),
            "glu_binaries_after_first_warmup": self.after_first_warmup,
            "steps": self.steps,
        }


def install(probe: Probe) -> None:
    """Wrap the dispatch decision and the per-layer warm-up, and hand every trainer a callback that records each step."""
    decide = EPGptOssMoELayer._uses_fused_bias_glu
    warm = EPGptOssMoELayer._warm_expert_kernels
    trainer_init = transformers.Trainer.__init__

    @functools.wraps(decide)
    def recorded_decide(self, tokens, gate_bias, up_bias, dtype):
        reads = decide(self, tokens, gate_bias, up_bias, dtype)
        probe.record_dispatch(self, reads, gate_bias, up_bias, dtype)
        return reads

    @functools.wraps(warm)
    def recorded_warm(self, *args, **kwargs):
        first = probe.after_first_warmup is None and not self._expert_kernels_warmed
        probe.in_warmup = True
        try:
            warm(self, *args, **kwargs)
        finally:
            probe.in_warmup = False
        # The first layer's warm-up runs before any layer's real expert compute: a binary first counted later was
        # compiled by a real step.
        if first:
            probe.after_first_warmup = glu_binaries()

    class StepRecorder(transformers.TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            probe.record_step(state.global_step)

        def on_train_end(self, args, state, control, **kwargs):
            say("PROBE " + json.dumps(probe.report()))

    @functools.wraps(trainer_init)
    def recorded_init(self, *args, **kwargs):
        trainer_init(self, *args, **kwargs)
        self.add_callback(StepRecorder())

    EPGptOssMoELayer._uses_fused_bias_glu = recorded_decide
    EPGptOssMoELayer._warm_expert_kernels = recorded_warm
    transformers.Trainer.__init__ = recorded_init


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("usage: probe.py <training script, relative to the tree> <config.yaml> [halo args]")
    install(Probe())
    sys.argv = [str(Path.cwd() / sys.argv[1]), *sys.argv[2:]]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
