"""B1-auxcache bit-identity check: the cached router-aux-loss coef returns byte-identical losses to the stock
per-micro-batch read, and the warm path never touches the module tree.

Builds unsloth/gpt-oss-20b-BF16 on the meta device with the recipe's LoRA, drives
SFTTrainer._weigh_router_aux_loss through a stub trainer on both its loss paths, then re-times the warm call.

Run: python competition/gpt_oss_b1_gaps/auxcache_check.py  (prints one JSON object, exits 1 on a mismatch)
"""

import json
import statistics
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, "/workspace")

import torch  # noqa: E402
from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoConfig, AutoModelForCausalLM  # noqa: E402

import halo.trainers.sft as sft_mod  # noqa: E402
from halo.models.introspection.unwrapping import base_transformers_model  # noqa: E402
from halo.models.moe.config_fields import require_router_aux_loss_coef  # noqa: E402


def bench(fn, reps=21, warm=3):
    for _ in range(warm):
        fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return {"min_ms": round(min(samples), 4), "median_ms": round(statistics.median(samples), 4)}


def main():
    cfg = AutoConfig.from_pretrained(
        "unsloth/gpt-oss-20b-BF16", revision="cc89b3e7fd423253264883a80a4fa5abc619649f"
    )
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, attn_implementation="eager")
    model = get_peft_model(
        model,
        LoraConfig(r=64, lora_alpha=128, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
    )

    trainer = sft_mod.DistributedSFTTrainer.__new__(sft_mod.DistributedSFTTrainer)
    trainer.label_smoother = None
    trainer.compute_loss_func = None
    trainer.current_gradient_accumulation_steps = 1
    trainer.args = SimpleNamespace(average_tokens_across_devices=False)

    loss = torch.tensor(2.0, dtype=torch.bfloat16)
    aux = torch.tensor(0.5, dtype=torch.bfloat16)
    outputs = {"aux_loss": aux}
    report = {"checks": {}}

    # Stock reference, computed straight off the config with the same ops and order as the stock method.
    coef = require_router_aux_loss_coef(base_transformers_model(model).config)
    weighted = coef * aux.to(loss.dtype)
    stock_train_path = loss - weighted * 1 + weighted / 1

    got_first = trainer._weigh_router_aux_loss(model, loss, outputs, 8)
    report["checks"]["train_path_first_call_bit_identical"] = bool(torch.equal(got_first, stock_train_path))

    # The warm path must not unwrap: make the unwrap explode, then call again on both loss paths.
    def _boom(*args, **kwargs):
        raise RuntimeError("unwrap called on a warm cache")

    original = sft_mod.base_transformers_model
    sft_mod.base_transformers_model = _boom
    try:
        got_warm = trainer._weigh_router_aux_loss(model, loss, outputs, 8)
        report["checks"]["train_path_warm_cache_bit_identical"] = bool(torch.equal(got_warm, stock_train_path))

        trainer.compute_loss_func = lambda *a, **k: None  # forward-omits-aux path: loss - 0 + weighted
        stock_eval_path = loss - 0.0 * 1 + weighted / 1
        got_eval = trainer._weigh_router_aux_loss(model, loss, outputs, 8)
        report["checks"]["forward_omits_aux_path_bit_identical"] = bool(torch.equal(got_eval, stock_eval_path))
    finally:
        sft_mod.base_transformers_model = original

    trainer.compute_loss_func = None

    # A re-prepared (different-object) wrapper must miss the cache and still read the config, not a stale value.
    class Wrapper(torch.nn.Module):
        """Mimics an accelerate re-wrap: a new object holding the model under ``module``."""

        def __init__(self, inner):
            super().__init__()
            self.module = inner

    wrapped = Wrapper(model)
    got_rewrapped = trainer._weigh_router_aux_loss(wrapped, loss, outputs, 8)
    report["checks"]["rewrapped_model_refreshes_cache_bit_identical"] = bool(
        torch.equal(got_rewrapped, stock_train_path)
    )

    # aux_loss absent, or a step outside the num_items_in_batch path, must return the loss untouched.
    report["checks"]["no_aux_returns_same_object"] = trainer._weigh_router_aux_loss(model, loss, {}, 8) is loss
    report["checks"]["no_num_items_returns_same_object"] = (
        trainer._weigh_router_aux_loss(model, loss, outputs, None) is loss
    )

    report["cold_call_ms"] = bench(
        lambda: require_router_aux_loss_coef(base_transformers_model(model).config), reps=7, warm=1
    )
    report["warm_weigh_call_ms"] = bench(lambda: trainer._weigh_router_aux_loss(model, loss, outputs, 8))
    report["coef"] = coef

    print(json.dumps(report, indent=2))  # noqa: T201 - stdout is what the job reports
    if not all(report["checks"].values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
