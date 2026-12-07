"""Plan optional retention for single-device live-sinks GPT-OSS LoRA before training starts."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GptOssMemoryPlan:
    logits_bytes: int
    gradient_logits_bytes: int
    allow_deferred_ce: bool
    allow_attention_replay: bool
    allow_projection_replay: bool
    allow_expert_gemm_replay: bool
    allow_expert_block_replay: bool


def plan_gpt_oss_memory(
    *, microbatch_size: int, sequence_length: int, vocab_size: int, device_bytes: int
) -> GptOssMemoryPlan:
    """Budget the two dense BF16 logit planes from the upper training shape, not from live allocator state.

    One fifth of device capacity admits the validated 32K single-sample shape on H200 but not the 8K x 8
    allocation failure. This is an admission estimate, not a proof of fit. When the planes exceed the budget,
    start with stock CE and no optional replay retention. Admitted replay still has its original eligibility
    checks, including the expert allocator cutoff that tapers capture on long single-sample sequences.
    """
    for size in (microbatch_size, sequence_length, vocab_size, device_bytes):
        if type(size) is not int or size <= 0:
            raise ValueError("expected positive integer shape and device sizes")
    plane_bytes = microbatch_size * sequence_length * vocab_size * 2
    admit = 5 * (2 * plane_bytes) <= device_bytes
    return GptOssMemoryPlan(
        logits_bytes=plane_bytes,
        gradient_logits_bytes=plane_bytes,
        allow_deferred_ce=admit,
        allow_attention_replay=admit,
        allow_projection_replay=admit,
        allow_expert_gemm_replay=admit,
        allow_expert_block_replay=admit,
    )
