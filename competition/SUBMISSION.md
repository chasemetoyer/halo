# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): none. The benchmark is our own (`competition/gpt_oss_sinks/run.sh`), on the rows the kit builds for `gpt-oss-20b-sft-par-ep1`
- Best-use tracks: modal
- Team lead: @chasemetoyer
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

On one GPU, Halo's live-sinks LoRA recipe for gpt-oss-20b runs each decoder layer twice under reentrant checkpointing. Most of the second pass is frozen work: the attention projections, the flex attention with sinks and the expert GEMMs. This change keeps those outputs from the forward and replays them in the recompute, so the backward gets the same inputs without running them again (`halo/models/attention/`, `halo/distributed/expert_parallel/`). The frozen expert biases are applied inside the fused GLU and the weighted unpermute instead of in separate gathers and adds (`halo/kernels/fused_glu.py`, `halo/kernels/moe_permute.py`). A deferred bf16 cross-entropy keeps per-row statistics instead of an fp32 copy of the logits and reproduces Liger's loss bits (`halo/kernels/deferred_cross_entropy.py`), and AdamWBF16 batches its launches on Hopper as stock does on Blackwell. A memory plan made before training (`halo/models/gpt_oss_memory_plan.py`) turns the replays off at shapes whose logits would not leave room for them, so every point still fits at stock's largest batch.

## Result

13044.1 → 15566.1 tokens per second per GPU over the 12 required points: the geometric mean of the base rates, then that times the kit's row gain. Measured on one H200 with gpt-oss-20b, LoRA r64, live sinks, seed 42, 3 timed launches per side per point. Base and head ran in one job on the same GPU. Losses, gradient norms and batch digests matched the base launch bit for bit (details in the manifest's notes).

- seq 1k, batch 1: 4570.5 → 5467.8 tok/s (faster)
- seq 1k, largest batch that fits (32): 19424.8 → 24298.7 tok/s (faster)
- seq 2k, batch 1: 9243.9 → 10559.4 tok/s (faster)
- seq 2k, largest batch that fits (32): 18793.0 → 20496.6 tok/s (faster)
- seq 4k, batch 1: 14566.5 → 21012.7 tok/s (faster)
- seq 4k, largest batch that fits (16): 17945.6 → 19516.3 tok/s (faster)
- seq 8k, batch 1: 15399.4 → 21844.6 tok/s (faster)
- seq 8k, largest batch that fits (8): 16447.3 → 17765.0 tok/s (faster)
- seq 16k, batch 1: 14068.7 → 18865.7 tok/s (faster)
- seq 16k, largest batch that fits (4): 14066.6 → 14997.7 tok/s (faster)
- seq 32k, batch 1: 11028.2 → 13694.7 tok/s (faster)
- seq 32k, largest batch that fits (2): 10887.8 → 11413.3 tok/s (faster)

## How to reproduce

```bash
f=$(mktemp) && curl -fsSL https://raw.githubusercontent.com/chasemetoyer/halo/eb28bd091026c1d6dc42ff811dc60f07d13c9d7a/competition/gpt_oss_sinks/run.sh -o "$f" && bash "$f"
```

One H200; about 3 minutes on a cold cache, including the model download. It defaults to seq 8192 at batch 1. `SEQ` and `BATCH` select any other point, for example `SEQ=32768 BATCH=2`. The A/B driver that measured every point is `competition/gpt_oss_sinks/final_matrix.py`, and its records are in `competition/gpt_oss_sinks/results/final-12/`.

## What it builds on

- [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) v0.8.4: the deferred cross-entropy reproduces its fp32 cross-entropy numerics, launch shape and reduction order, so losses stay bit-identical to stock.

## Limits

Measured only on one H200, at ep1, with this recipe, from 1k to 32k tokens. Not run: other GPUs, EP above 1, ETP, CP, PP, multi-node, full fine-tunes, other MoE families. The replays raise peak memory at the points that use them, and the largest-batch points above 1k run without them, so they gain less. Several changes reach runs outside this recipe by default: expert GEMM replay for every MoE family's LoRA runs, the deferred cross-entropy wherever Liger's is on, and AdamWBF16's batched launch on every Hopper bf16 run. Their tests run on one GPU or on CPU. Seven changed files are on Halo's sensitive-path list. The manifest's `limitations` field lists all of them.

## Acknowledgment

- Rules read and accepted by: @chasemetoyer, 2026-12-02
