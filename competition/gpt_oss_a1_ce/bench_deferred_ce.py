#!/usr/bin/env python
"""Paired H200 kill-test benchmark for A1-3 Deferred BF16 Cross-Entropy at gpt-oss-20b recipe shapes:
``B=1, V=201088, S in {8192, 2048}``, checking uint8 bit-identity on loss + d_logits + output.logits,
peak CUDA memory, and paired alternating block latency against stock ``ForCausalLMLoss`` + Liger 0.8.4."""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

import torch
from transformers.loss import loss_utils

from halo.kernels.deferred_cross_entropy import warm_deferred_cross_entropy_kernels
from halo.model_loading.liger.cross_entropy import (
    _LOSS_UTILS_NN,
    _TORCH_FOR_CAUSAL_LM_LOSS,
    patch_loss_utils_cross_entropy,
)

VOCAB_SIZE = 201088
BLOCKS = 30
REPS = 1
WARMUP_BLOCKS = 4


def _uint8_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(
        torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))
    )


def _bootstrap_ci95(diffs: list[float], n_boot: int = 2000) -> list[float]:
    rng = random.Random(42)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    return [means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]]


def _stock_loss_call(logits, labels, num_items):
    orig_nn = loss_utils.nn
    loss_utils.nn = _LOSS_UTILS_NN
    try:
        return _TORCH_FOR_CAUSAL_LM_LOSS(logits, labels, VOCAB_SIZE, num_items_in_batch=num_items)
    finally:
        loss_utils.nn = orig_nn


def _measure_case(seq_len: int, ignore_frac: float, label: str) -> dict:
    device = torch.device("cuda")
    torch.manual_seed(100 + seq_len)
    base_logits = (torch.randn((1, seq_len, VOCAB_SIZE), dtype=torch.float32, device=device) * 3.0).to(torch.bfloat16)
    base_logits[0, 0, :2] = torch.tensor([0.0, -0.0], dtype=torch.bfloat16, device=device)
    labels = torch.randint(0, VOCAB_SIZE, (1, seq_len), dtype=torch.long, device=device)
    n_ignored = int(seq_len * ignore_frac)
    if n_ignored > 0:
        labels[0, :n_ignored] = -100
    num_items = torch.tensor(int((labels[:, 1:] != -100).sum().item()), dtype=torch.long, device=device)

    # 1. Exact uint8 bit-identity + peak memory check before any timing.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    x_stock = base_logits.detach().clone().requires_grad_(True)
    loss_s = _stock_loss_call(x_stock, labels, num_items)
    loss_s.backward()
    torch.cuda.synchronize()
    peak_stock_bytes = torch.cuda.max_memory_allocated()
    loss_s_cpu = loss_s.detach().cpu()
    grad_s_cpu = x_stock.grad.detach().cpu()
    del x_stock, loss_s
    torch.cuda.empty_cache()

    orig_nn = loss_utils.nn
    orig_fn = loss_utils.ForCausalLMLoss
    orig_map = dict(loss_utils.LOSS_MAPPING)
    patch_loss_utils_cross_entropy()
    try:
        torch.cuda.reset_peak_memory_stats()
        x_cand = base_logits.detach().clone().requires_grad_(True)
        loss_c = loss_utils.ForCausalLMLoss(x_cand, labels, VOCAB_SIZE, num_items_in_batch=num_items)
        loss_c.backward()
        torch.cuda.synchronize()
        peak_cand_bytes = torch.cuda.max_memory_allocated()
        loss_match = _uint8_equal(loss_c.detach().cpu(), loss_s_cpu)
        grad_match = _uint8_equal(x_cand.grad.detach().cpu(), grad_s_cpu)
        logits_unmutated = _uint8_equal(x_cand.detach(), base_logits)
        del x_cand, loss_c
        torch.cuda.empty_cache()

        assert loss_match, f"{label}: fp32 loss uint8 mismatch"
        assert grad_match, f"{label}: d_logits bf16 uint8 mismatch"
        assert logits_unmutated, f"{label}: input logits were mutated"

        # 2. Paired alternating blocks on the same live input plane.
        x = base_logits.detach().requires_grad_(True)

        def run_stock() -> None:
            x.grad = None
            loss_val = _stock_loss_call(x, labels, num_items)
            loss_val.backward()

        def run_cand() -> None:
            x.grad = None
            loss_val = loss_utils.ForCausalLMLoss(x, labels, VOCAB_SIZE, num_items_in_batch=num_items)
            loss_val.backward()

        stock_ms: list[float] = []
        cand_ms: list[float] = []
        for idx in range(WARMUP_BLOCKS + BLOCKS):
            order = (run_stock, run_cand) if idx % 2 == 0 else (run_cand, run_stock)
            pair_t: dict[object, float] = {}
            for fn in order:
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize()
                s.record()
                for _ in range(REPS):
                    fn()
                e.record()
                e.synchronize()
                pair_t[fn] = s.elapsed_time(e)
            if idx >= WARMUP_BLOCKS:
                stock_ms.append(pair_t[run_stock])
                cand_ms.append(pair_t[run_cand])
    finally:
        loss_utils.nn = orig_nn
        loss_utils.ForCausalLMLoss = orig_fn
        loss_utils.LOSS_MAPPING.clear()
        loss_utils.LOSS_MAPPING.update(orig_map)

    diffs = [s - c for s, c in zip(stock_ms, cand_ms, strict=True)]
    saved_med = statistics.median(diffs)
    ci95 = _bootstrap_ci95(diffs)
    verdict = (
        "ADVANCE"
        if ci95[0] >= 3.0 or (seq_len == 8192 and ci95[0] >= 3.0)
        else ("KILL_BELOW_BAR" if seq_len == 8192 else "NO_REGRESSION")
    )
    if seq_len == 2048:
        verdict = "PASS" if ci95[0] > -0.5 else "REGRESSION"
    return {
        "case": label,
        "seq_len": seq_len,
        "ignore_frac": ignore_frac,
        "num_items_in_batch": int(num_items.item()),
        "loss_uint8_match": loss_match,
        "d_logits_uint8_match": grad_match,
        "logits_unmutated": logits_unmutated,
        "peak_stock_gib": peak_stock_bytes / (1024**3),
        "peak_cand_gib": peak_cand_bytes / (1024**3),
        "peak_saved_gib": (peak_stock_bytes - peak_cand_bytes) / (1024**3),
        "stock_med_ms": statistics.median(stock_ms),
        "cand_med_ms": statistics.median(cand_ms),
        "saved_med_ms": saved_med,
        "ci95_ms": ci95,
        "verdict": verdict,
    }


def main() -> None:
    warm_deferred_cross_entropy_kernels(VOCAB_SIZE, torch.device("cuda"))
    results = [
        _measure_case(8192, 0.5, "8192-half_ignored"),
        _measure_case(8192, 0.0, "8192-all_active"),
        _measure_case(2048, 0.5, "2048-half_ignored"),
    ]
    out_path = Path("/tmp/deferred-ce.json")
    payload = json.dumps(results, indent=2) + "\n"
    out_path.write_text(payload)
    sys.stdout.write(payload)


if __name__ == "__main__":
    main()
