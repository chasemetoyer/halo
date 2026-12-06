"""Run a stock Halo training script and save every trainable parameter's gradient at each optimizer step, after
clipping and before the update, as ``step-<n>.pt`` in ``$GRADS_OUT``: two trees' adapters compared tensor by tensor.

Usage, from the tree being measured: ``python <path to this file> <script> <config.yaml> [args]``. Run by path, it
needs no copy in the measured tree."""

import os
import runpy
import sys
from pathlib import Path

import torch
import transformers

# The measured tree is the working directory; run by path, this file's own folder would come first on the path.
sys.path.insert(0, str(Path.cwd()))


class GradientSaver(transformers.TrainerCallback):
    """Each optimizer step's gradients of the trainable parameters, by name, copied to the host."""

    def __init__(self, out: Path):
        self.out = out

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        grads = {
            name: param.grad.detach().cpu().clone()
            for name, param in model.named_parameters()
            if param.requires_grad and param.grad is not None
        }
        if not grads:
            raise RuntimeError(
                "no trainable parameter holds a gradient at the optimizer step, so there is none to save"
            )
        torch.save(grads, self.out / f"step-{state.global_step + 1}.pt")


def main() -> None:
    if len(sys.argv) < 3 or "GRADS_OUT" not in os.environ:
        raise SystemExit("usage: GRADS_OUT=<dir> adapter_grads.py <script, relative to the tree> <config.yaml> [args]")
    out = Path(os.environ["GRADS_OUT"])
    out.mkdir(parents=True, exist_ok=True)
    trainer_init = transformers.Trainer.__init__

    def init_with_saver(self, *args, **kwargs):
        trainer_init(self, *args, **kwargs)
        self.add_callback(GradientSaver(out))

    transformers.Trainer.__init__ = init_with_saver
    sys.argv = [str(Path.cwd() / sys.argv[1]), *sys.argv[2:]]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
