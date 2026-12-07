import importlib.util
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "gpt_oss_memory_plan", Path(__file__).resolve().parents[3] / "halo/models/gpt_oss_memory_plan.py"
)
_module = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _module
_spec.loader.exec_module(_module)
plan_gpt_oss_memory = _module.plan_gpt_oss_memory

# P0 reported total device capacity of 139.80 GiB. Round down for the admission check.
H200_BYTES = 139 * (1 << 30)
VOCAB = 201088


@pytest.mark.parametrize("length", [1024, 2048, 4096, 8192, 16384, 32768])
def test_all_batch_one_points_keep_original_feature_admission(length):
    plan = plan_gpt_oss_memory(microbatch_size=1, sequence_length=length, vocab_size=VOCAB, device_bytes=H200_BYTES)
    assert plan.allow_attention_replay and plan.allow_projection_replay
    assert plan.allow_expert_gemm_replay and plan.allow_expert_block_replay


def test_stock_selected_8k_batch_declines_all_optional_replay_retention():
    plan = plan_gpt_oss_memory(microbatch_size=8, sequence_length=8192, vocab_size=VOCAB, device_bytes=H200_BYTES)
    assert plan.logits_bytes == plan.gradient_logits_bytes == 26357006336
    assert not (plan.allow_attention_replay or plan.allow_projection_replay)
    assert not (plan.allow_expert_gemm_replay or plan.allow_expert_block_replay)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
