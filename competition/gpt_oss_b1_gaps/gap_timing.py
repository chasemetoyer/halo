"""B1 kill test: what do the per-step CPU-side calls of the live-sinks LoRA recipe cost, with no GPU and no
profiler? Builds unsloth/gpt-oss-20b-BF16 on the meta device, wraps it with the recipe's attention-only LoRA
(r64/alpha128 on q/k/v/o_proj), and times with perf_counter the calls run 13's traces showed inside the big idle
gaps: base_transformers_model (x3 extract_model_from_parallel inside), model.train(), trainable_clip_params and
zero_grad. CPU-side Python costs only; nothing here touches CUDA.

Run: python competition/gpt_oss_b1_gaps/gap_timing.py  (prints one JSON object)
"""

import json
import statistics
import sys
import time

sys.path.insert(0, "/workspace")

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

from halo.models.introspection.unwrapping import base_transformers_model, unwrap_framework_wrappers  # noqa: E402
from halo.models.moe.config_fields import require_router_aux_loss_coef  # noqa: E402

try:
    from accelerate.utils import is_peft_available
except ImportError:  # version-dependent location
    is_peft_available = None

try:
    from halo.trainers.parallelism.grad_clipping import trainable_clip_params
except ImportError:
    trainable_clip_params = None

REPS = 7
WARM = 3


def bench(fn, reps=REPS, warm=WARM):
    for _ in range(warm):
        fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return {
        "min_ms": round(min(samples), 3),
        "median_ms": round(statistics.median(samples), 3),
        "max_ms": round(max(samples), 3),
    }


def main():
    t0 = time.perf_counter()
    cfg = AutoConfig.from_pretrained(
        "unsloth/gpt-oss-20b-BF16", revision="cc89b3e7fd423253264883a80a4fa5abc619649f"
    )
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    lora = LoraConfig(
        r=64,
        lora_alpha=128,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    build_ms = (time.perf_counter() - t0) * 1e3

    n_modules = sum(1 for _ in model.modules())
    n_params = sum(1 for _ in model.parameters())
    n_trainable = sum(1 for p in model.parameters() if p.requires_grad)

    out = {
        "torch": torch.__version__,
        "build_ms": round(build_ms, 1),
        "n_modules": n_modules,
        "n_params": n_params,
        "n_trainable_params": n_trainable,
    }

    # The _weigh_router_aux_loss chain, and inside it each framework-unwrap pass separately.
    out["weigh_router_aux_loss_unwrap+coef"] = bench(
        lambda: require_router_aux_loss_coef(base_transformers_model(model).config)
    )
    out["base_transformers_model"] = bench(lambda: base_transformers_model(model))
    out["extract_model_from_parallel_once"] = bench(lambda: unwrap_framework_wrappers(model))

    out["is_peft_available"] = bench(is_peft_available) if is_peft_available else "unavailable"

    # model.train() with the flag actually flipping, as at a step start.
    def train_cycle():
        model.train(False)
        model.train()

    out["model_train_cycle"] = bench(train_cycle)

    # Clipping's parameter filter, once over the module (as halo's clips call it) and once over a generator.
    if trainable_clip_params is not None:
        out["trainable_clip_params_module"] = bench(lambda: trainable_clip_params(model))
        out["trainable_clip_params_generator"] = bench(lambda: trainable_clip_params(model.parameters()))
    else:
        out["trainable_clip_params"] = "unavailable"

    out["zero_grad_set_to_none"] = bench(lambda: model.zero_grad(set_to_none=True))

    print(json.dumps(out, indent=2))  # noqa: T201 - stdout is what the job reports


if __name__ == "__main__":
    main()
