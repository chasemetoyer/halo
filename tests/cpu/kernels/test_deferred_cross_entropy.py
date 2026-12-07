#!/usr/bin/env python
"""CPU contract tests for deferred-gradient bf16 cross-entropy routing and fallbacks. GPU bit-identity and memory
savings run in ``tests/gpu/kernels/test_deferred_cross_entropy.py``."""

import pytest
import torch
from transformers import PreTrainedModel
from transformers.loss import loss_utils

from halo.kernels.deferred_cross_entropy import deferred_cross_entropy, warm_deferred_cross_entropy_kernels
from halo.model_loading.liger import cross_entropy as ce_mod
from halo.model_loading.liger.cross_entropy import (
    _TORCH_FOR_CAUSAL_LM_LOSS,
    configure_model_deferred_ce,
    deferred_for_causal_lm_loss,
    patch_loss_utils_cross_entropy,
)
from halo.models import kernel_warmups
from tests.common.fake_cuda import CudaLike


@pytest.fixture
def patched_loss_utils():
    orig_nn = loss_utils.nn
    orig_fn = loss_utils.ForCausalLMLoss
    orig_mapping = dict(loss_utils.LOSS_MAPPING)
    orig_warmups = list(kernel_warmups._warmups)
    patch_loss_utils_cross_entropy()
    yield
    loss_utils.nn = orig_nn
    loss_utils.ForCausalLMLoss = orig_fn
    loss_utils.LOSS_MAPPING.clear()
    loss_utils.LOSS_MAPPING.update(orig_mapping)
    kernel_warmups._warmups[:] = orig_warmups


def test_patch_routes_for_causal_lm_and_mapping_idempotently(patched_loss_utils):
    assert loss_utils.ForCausalLMLoss is deferred_for_causal_lm_loss
    assert loss_utils.LOSS_MAPPING["ForCausalLM"] is deferred_for_causal_lm_loss
    assert ce_mod._warm_deferred_cross_entropy in kernel_warmups._warmups

    patch_loss_utils_cross_entropy()
    assert kernel_warmups._warmups.count(ce_mod._warm_deferred_cross_entropy) == 1


@pytest.mark.parametrize("explicit", [False, True])
def test_memory_plan_refusal_is_model_local_and_reversible(patched_loss_utils, explicit):
    class TinyLM(torch.nn.Module):
        loss_type = "ForCausalLM"
        loss_function = PreTrainedModel.loss_function

    denied, admitted = TinyLM(), TinyLM()
    if explicit:
        denied.loss_function = deferred_for_causal_lm_loss
    configure_model_deferred_ce(denied, enabled=False)
    configure_model_deferred_ce(admitted, enabled=True)
    configure_model_deferred_ce(denied, enabled=False)
    assert denied.loss_function is _TORCH_FOR_CAUSAL_LM_LOSS
    assert admitted.loss_function is deferred_for_causal_lm_loss
    assert loss_utils.LOSS_MAPPING["ForCausalLM"] is deferred_for_causal_lm_loss
    assert loss_utils.nn.functional.cross_entropy is ce_mod.liger_cross_entropy
    configure_model_deferred_ce(denied, enabled=True)
    assert denied.loss_function is deferred_for_causal_lm_loss
    assert hasattr(denied, "_loss_function") == explicit


def test_falls_back_when_loss_utils_nn_is_overridden(patched_loss_utils):
    calls = []

    def sentinel(*args, **kwargs):
        calls.append(True)
        return torch.tensor(0.0)

    logits = torch.randn(1, 4, 11).as_subclass(CudaLike)
    logits.data = logits.data.to(torch.bfloat16)
    labels = torch.randint(0, 11, (1, 4))

    loss_utils.nn = torch.nn
    out = deferred_for_causal_lm_loss(logits.to(torch.float32), labels, vocab_size=11)
    assert out.dtype == torch.float32

    class _FakeF:
        cross_entropy = staticmethod(sentinel)
        pad = staticmethod(torch.nn.functional.pad)

    class _FakeNN:
        functional = _FakeF

    loss_utils.nn = _FakeNN
    loss_utils.ForCausalLMLoss(torch.randn(1, 4, 11, dtype=torch.bfloat16), labels, vocab_size=11)
    assert calls


def test_deferred_cross_entropy_rejects_cpu_and_non_bf16():
    logits = torch.randn(4, 8, dtype=torch.bfloat16)
    targets = torch.randint(0, 8, (4,))
    with pytest.raises(ValueError, match="Expected CUDA bfloat16 logits"):
        deferred_cross_entropy(logits, targets)

    fp32_cuda = torch.randn(4, 8, dtype=torch.float32).as_subclass(CudaLike)
    with pytest.raises(ValueError, match="Expected CUDA bfloat16 logits"):
        deferred_cross_entropy(fp32_cuda, targets)

    with pytest.raises(ValueError, match="Unsupported reduction"):
        bf16_cuda = torch.randn(4, 8, dtype=torch.bfloat16).as_subclass(CudaLike)
        deferred_cross_entropy(bf16_cuda, targets, reduction="none")


def test_fake_cuda_routes_eligible_bf16_and_skips_fp32_or_kwargs(monkeypatch, patched_loss_utils):
    seen = []

    def fake_deferred(logits_2d, targets, *, ignore_index=-100, reduction="sum"):
        seen.append((logits_2d.shape, logits_2d.dtype, targets.shape, ignore_index, reduction))
        return logits_2d.new_zeros((), dtype=torch.float32)

    monkeypatch.setattr(ce_mod, "deferred_cross_entropy", fake_deferred)

    bf16_cuda = torch.randn(1, 4, 11, dtype=torch.bfloat16).as_subclass(CudaLike)
    labels = torch.tensor([[1, 2, 3, -100]])
    num_items = torch.tensor(3, dtype=torch.long)

    out = loss_utils.ForCausalLMLoss(
        bf16_cuda,
        labels,
        vocab_size=11,
        num_items_in_batch=num_items,
        skip_logits=True,
        return_token_accuracy=True,
        use_token_scaling=False,
    )
    assert seen == [((4, 11), torch.bfloat16, (4,), -100, "sum")]
    assert out.dtype == torch.float32

    seen.clear()
    fallback_calls = []

    def fake_torch_causal(*args, **kwargs):
        fallback_calls.append(kwargs)
        return torch.tensor(1.0)

    monkeypatch.setattr(ce_mod, "_TORCH_FOR_CAUSAL_LM_LOSS", fake_torch_causal)
    fp32_cuda = torch.randn(1, 4, 11, dtype=torch.float32).as_subclass(CudaLike)
    loss_utils.ForCausalLMLoss(fp32_cuda, labels, vocab_size=11, num_items_in_batch=num_items)
    loss_utils.ForCausalLMLoss(bf16_cuda, labels, vocab_size=11, label_smoothing=0.1)
    assert not seen
    assert len(fallback_calls) == 2


def test_warmup_is_noop_on_cpu():
    warm_deferred_cross_entropy_kernels(128, torch.device("cpu"))
    assert callable(_TORCH_FOR_CAUSAL_LM_LOSS)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
