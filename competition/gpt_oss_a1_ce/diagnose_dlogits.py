#!/usr/bin/env python
"""Where ``deferred_cross_entropy``'s d_logits differs from stock's at the recipe shape, element by element: how many
bf16 elements differ, by how many ulps, and whether they sit in the target column, in a few rows or everywhere."""

from __future__ import annotations

import json
import sys

import torch
from transformers.loss import loss_utils

from halo.model_loading.liger.cross_entropy import (
    _LOSS_UTILS_NN,
    _TORCH_FOR_CAUSAL_LM_LOSS,
    patch_loss_utils_cross_entropy,
)

VOCAB = 201088
SEQ = 2048


def _gradient(call, logits: torch.Tensor, labels: torch.Tensor, num_items: torch.Tensor) -> torch.Tensor:
    x = logits.detach().clone().requires_grad_(True)
    call(x, labels, VOCAB, num_items_in_batch=num_items).backward()
    return x.grad.detach()


def main() -> None:
    torch.manual_seed(1234 + SEQ)
    logits = (torch.randn((1, SEQ, VOCAB), dtype=torch.float32) * 3.0).to(torch.bfloat16).cuda()
    logits[0, 0, :4] = torch.tensor([0.0, -0.0, 20.0, -20.0], dtype=torch.bfloat16, device="cuda")
    labels = torch.randint(0, VOCAB, (1, SEQ), dtype=torch.long).cuda()
    labels[0, : SEQ // 2] = -100
    num_items = (labels[:, 1:] != -100).sum().to(torch.long)

    loss_utils.nn = _LOSS_UTILS_NN
    stock = _gradient(_TORCH_FOR_CAUSAL_LM_LOSS, logits, labels, num_items)
    patch_loss_utils_cross_entropy()
    deferred = _gradient(loss_utils.ForCausalLMLoss, logits, labels, num_items)

    # Rows of the gradient follow the shifted labels: row r is scored against labels[r + 1].
    shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].reshape(-1)
    stock_bits, deferred_bits = (
        stock.reshape(-1, VOCAB).view(torch.int16),
        deferred.reshape(-1, VOCAB).view(torch.int16),
    )
    differs = stock_bits != deferred_bits
    rows, cols = differs.nonzero(as_tuple=True)
    ulps = (stock_bits[rows, cols].to(torch.int32) - deferred_bits[rows, cols].to(torch.int32)).abs()
    report = {
        "seq": SEQ,
        "elements": stock_bits.numel(),
        "differing": int(differs.sum()),
        "differing_rows": int(torch.unique(rows).numel()),
        "in_target_column": int((cols == shifted[rows]).sum()),
        "in_ignored_rows": int((shifted[rows] == -100).sum()),
        "max_ulps": int(ulps.max()) if ulps.numel() else 0,
        "ulp_histogram": {str(k): int((ulps == k).sum()) for k in range(1, 5)},
        "first_rows": rows[:8].tolist(),
        "first_cols": cols[:8].tolist(),
        "stock_sample": stock.reshape(-1, VOCAB)[rows[:4], cols[:4]].float().tolist(),
        "deferred_sample": deferred.reshape(-1, VOCAB)[rows[:4], cols[:4]].float().tolist(),
    }
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
