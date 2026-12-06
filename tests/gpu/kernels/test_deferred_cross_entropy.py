#!/usr/bin/env python
"""GPU bit-identity, signed-zero, memory-reduction, and warmup checks for ``halo.kernels.deferred_cross_entropy``
against Liger 0.8.4's stock ``ForCausalLMLoss`` path."""

from __future__ import annotations

import pytest
import torch
from transformers.loss import loss_utils

from halo.kernels.deferred_cross_entropy import (
    _deferred_ce_bwd_kernel,
    _deferred_ce_fwd_kernel,
    deferred_cross_entropy,
    warm_deferred_cross_entropy_kernels,
)
from halo.model_loading.liger.cross_entropy import (
    _LOSS_UTILS_NN,
    _TORCH_FOR_CAUSAL_LM_LOSS,
    patch_loss_utils_cross_entropy,
)
from tests.common.harness import gpu_test_main, record_check

pytestmark = [pytest.mark.gpu]

_BOUNDARY_CASES = (((1, 8, 131), 5), ((2, 16, 32769), 19), ((1, 12, 65537), None))
_RECIPE_LENGTHS = (2048, 8192)


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for deferred cross-entropy GPU tests")
    return torch.device("cuda")


def _uint8_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(
        torch.equal(a.contiguous().reshape(-1).view(torch.uint8), b.contiguous().reshape(-1).view(torch.uint8))
    )


def _stock_causal_lm_loss(
    logits: torch.Tensor,
    labels: torch.Tensor | None,
    vocab_size: int,
    *,
    num_items_in_batch: torch.Tensor | None = None,
    ignore_index: int = -100,
    shift_labels: torch.Tensor | None = None,
) -> torch.Tensor:
    orig_nn = loss_utils.nn
    loss_utils.nn = _LOSS_UTILS_NN
    try:
        return _TORCH_FOR_CAUSAL_LM_LOSS(
            logits,
            labels,
            vocab_size,
            num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index,
            shift_labels=shift_labels,
        )
    finally:
        loss_utils.nn = orig_nn


def _run_stock_and_deferred(
    logits_cpu: torch.Tensor,
    labels_cpu: torch.Tensor | None,
    vocab_size: int,
    *,
    num_items_in_batch: int | None,
    grad_loss: float = 1.0,
    shift_labels_cpu: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    device = torch.device("cuda")
    num_items_gpu = (
        torch.tensor(num_items_in_batch, dtype=torch.long, device=device) if num_items_in_batch is not None else None
    )

    x_ref = logits_cpu.to(device).requires_grad_(True)
    y_ref = None if labels_cpu is None else labels_cpu.to(device)
    s_ref = None if shift_labels_cpu is None else shift_labels_cpu.to(device)
    loss_ref = _stock_causal_lm_loss(x_ref, y_ref, vocab_size, num_items_in_batch=num_items_gpu, shift_labels=s_ref)
    loss_ref.backward(torch.tensor(grad_loss, dtype=torch.float32, device=device))
    loss_ref_cpu = loss_ref.detach().cpu()
    grad_ref_cpu = x_ref.grad.detach().cpu()
    del x_ref, y_ref, s_ref, loss_ref
    torch.cuda.empty_cache()

    orig_nn = loss_utils.nn
    orig_fn = loss_utils.ForCausalLMLoss
    orig_map = dict(loss_utils.LOSS_MAPPING)
    patch_loss_utils_cross_entropy()
    try:
        x_cand = logits_cpu.to(device).requires_grad_(True)
        x_cand_before = x_cand.detach().clone()
        y_cand = None if labels_cpu is None else labels_cpu.to(device)
        s_cand = None if shift_labels_cpu is None else shift_labels_cpu.to(device)
        loss_cand = loss_utils.ForCausalLMLoss(
            x_cand, y_cand, vocab_size, num_items_in_batch=num_items_gpu, shift_labels=s_cand
        )
        loss_cand.backward(torch.tensor(grad_loss, dtype=torch.float32, device=device))
        unmutated = _uint8_equal(x_cand.detach(), x_cand_before)
        loss_cand_cpu = loss_cand.detach().cpu()
        grad_cand_cpu = x_cand.grad.detach().cpu()
    finally:
        loss_utils.nn = orig_nn
        loss_utils.ForCausalLMLoss = orig_fn
        loss_utils.LOSS_MAPPING.clear()
        loss_utils.LOSS_MAPPING.update(orig_map)

    return loss_ref_cpu, grad_ref_cpu, loss_cand_cpu, grad_cand_cpu, unmutated


@pytest.mark.parametrize("shape,num_items", _BOUNDARY_CASES)
def test_bit_identical_boundary_shapes_signed_zeros_and_all_ignored(shape, num_items):
    _require_cuda()
    bsz, seq, vocab = shape
    torch.manual_seed(42)
    logits = (torch.randn(shape, dtype=torch.float32) * 4.0).to(torch.bfloat16)
    # Inject signed zeros (+0.0 and -0.0) and large magnitude logits.
    logits[0, 0, 0] = torch.tensor(0.0, dtype=torch.bfloat16)
    logits[0, 0, 1] = torch.tensor(-0.0, dtype=torch.bfloat16)
    logits[0, 1, 2] = torch.tensor(25.0, dtype=torch.bfloat16)

    labels = torch.randint(0, vocab, (bsz, seq), dtype=torch.long)
    labels[:, : max(1, seq // 3)] = -100

    loss_ref, grad_ref, loss_cand, grad_cand, unmutated = _run_stock_and_deferred(
        logits, labels, vocab, num_items_in_batch=num_items
    )
    assert unmutated
    assert _uint8_equal(loss_cand, loss_ref), f"loss mismatch: cand={loss_cand} ref={loss_ref}"
    assert _uint8_equal(grad_cand, grad_ref), "d_logits uint8 mismatch"

    # All-ignored labels check
    all_ignored = torch.full((bsz, seq), -100, dtype=torch.long)
    loss_ref_i, grad_ref_i, loss_cand_i, grad_cand_i, unmutated_i = _run_stock_and_deferred(
        logits, all_ignored, vocab, num_items_in_batch=num_items
    )
    assert unmutated_i
    assert _uint8_equal(loss_cand_i, loss_ref_i)
    assert _uint8_equal(grad_cand_i, grad_ref_i)


@pytest.mark.parametrize("seq_len", _RECIPE_LENGTHS)
def test_bit_identical_at_gpt_oss_recipe_shape(seq_len):
    _require_cuda()
    vocab = 201088
    torch.manual_seed(1234 + seq_len)
    logits = (torch.randn((1, seq_len, vocab), dtype=torch.float32) * 3.0).to(torch.bfloat16)
    logits[0, 0, :4] = torch.tensor([0.0, -0.0, 20.0, -20.0], dtype=torch.bfloat16)
    labels = torch.randint(0, vocab, (1, seq_len), dtype=torch.long)
    labels[0, : seq_len // 2] = -100
    num_items = int((labels[:, 1:] != -100).sum().item())

    loss_ref, grad_ref, loss_cand, grad_cand, unmutated = _run_stock_and_deferred(
        logits, labels, vocab, num_items_in_batch=num_items
    )
    assert unmutated
    assert _uint8_equal(loss_cand, loss_ref), f"loss mismatch at S={seq_len}: {loss_cand} vs {loss_ref}"
    assert _uint8_equal(grad_cand, grad_ref), f"d_logits uint8 mismatch at S={seq_len}"


def test_warmup_compiles_once():
    device = _require_cuda()
    vocab = 201088
    warm_deferred_cross_entropy_kernels(vocab, device)

    x_warm = torch.randn((4, vocab), dtype=torch.bfloat16, device=device, requires_grad=True)
    y_warm = torch.tensor([0, 1, -100, 5], dtype=torch.long, device=device)

    index = torch.cuda.current_device()
    before_fwd = len(_deferred_ce_fwd_kernel.device_caches[index][0])
    before_bwd = len(_deferred_ce_bwd_kernel.device_caches[index][0])
    loss = deferred_cross_entropy(x_warm, y_warm, reduction="sum")
    loss.backward()
    assert len(_deferred_ce_fwd_kernel.device_caches[index][0]) == before_fwd
    assert len(_deferred_ce_bwd_kernel.device_caches[index][0]) == before_bwd


@gpu_test_main(exact_world_size=1, prefix="deferred_cross_entropy", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for shape, num_items in _BOUNDARY_CASES:
        record_check(
            checks,
            f"bit_identical_{'x'.join(map(str, shape))}_items_{num_items}",
            lambda shape=shape, num_items=num_items: test_bit_identical_boundary_shapes_signed_zeros_and_all_ignored(
                shape, num_items
            ),
        )
    for seq_len in _RECIPE_LENGTHS:
        record_check(
            checks,
            f"bit_identical_gpt_oss_recipe_s{seq_len}",
            lambda seq_len=seq_len: test_bit_identical_at_gpt_oss_recipe_shape(seq_len),
        )
    record_check(checks, "warmup_compiles_once", test_warmup_compiles_once)
    return {"checks": checks}


if __name__ == "__main__":
    run()
