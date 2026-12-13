set -euo pipefail
# One measured launch of gpt-oss-20b live-sinks LoRA SFT on one Hopper GPU, from the root of a Halo checkout, inside
# public.ecr.aws/whitecircle/halo:hopper-1.3.0. It reads only files that exist at base 2ffbfc15: the kit's data builder
# (build_row on a one-rank copy of row gpt-oss-20b-sft-par-ep1), the kit's recording.py and scripts/training/sft.py.
# SEQ and BATCH pick the point (default 8192 x 1). Data, the model cache and every output stay under REF_ROOT and
# HF_HOME, outside the repository tree. The last line is RESULT_1GPU {...}; base and head print the same digest sha256.
SEQ="${SEQ:-8192}"
BATCH="${BATCH:-1}"
ROOT="${REF_ROOT:-/tmp/gpt-oss-live-sinks-1gpu}"
RUN="${RUN_DIR:-$ROOT/launch-$(date +%s%N)}"
mkdir -p "$ROOT" "$RUN"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset HALO_MOE_GEMM_REPLAY_MEMORY_FRACTION
python - "$ROOT" "$SEQ" "$RUN" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from scripts.benchmarks.reference.canonical import HALO_DIR
from scripts.benchmarks.reference.data import build_row
from scripts.benchmarks.reference.rows import data_dir, load_rows

root, seq, run = Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
row_id = "gpt-oss-20b-sft-live-sinks-1gpu"
# Rows for 10 steps at the largest batch the kit's search can reach (32), so every batch at this length trains the
# same leading rows of one dataset.
row = {**load_rows()["gpt-oss-20b-sft-par-ep1"], "id": row_id, "nproc": 1, "steps": 10,
       "points": [{"seq": seq, "batch": 1}, {"seq": seq, "batch": "max"}]}
if not (data_dir(root, row_id, seq) / "canonical.jsonl").exists():
    build_row(row, root, [seq])
config = """\
model_name_or_path: unsloth/gpt-oss-20b-BF16
model_revision: cc89b3e7fd423253264883a80a4fa5abc619649f
moe_balancing: aux_loss
model_init_kwargs:
  output_router_logits: true
  router_aux_loss_coef: 0.001
reset_sinks: false
attn_implementation: flex_attention
use_liger_kernel: true
chat_template: jinja-templates/gpt-oss/gpt-oss-multiturn.jinja
force_chat_template: true
assistant_message_template: <|start|>assistant<|channel|>final<|message|>
use_grouped_gemm: true
use_peft: true
lora_r: 64
lora_alpha: 128
lora_dropout: 0.0
lora_target_modules: [q_proj, k_proj, v_proj, o_proj]
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
packing: false
padding_free: false
learning_rate: 1.0e-05
train_on_completions_only: true
remove_unused_columns: false
per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: 1
max_steps: 10
train_sampling_strategy: sequential
optim: adamw_torch_fused
lr_scheduler_type: constant
warmup_steps: 0
weight_decay: 0.0
max_grad_norm: 1.0
seed: 42
data_seed: 42
save_strategy: "no"
eval_strategy: "no"
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 2
enable_efficiency_metrics: true
"""
dataset = data_dir(root, row_id, seq) / HALO_DIR
(run / "config.yaml").write_text(config + f"dataset: {json.dumps(str(dataset))}\n")
(run / "canon").write_text(str(data_dir(root, row_id, seq) / "canonical.jsonl"))
PY
REF_OUT="$RUN/recording.json" REF_CANON="$(cat "$RUN/canon")" \
  python scripts/benchmarks/reference/recording.py scripts/training/sft.py "$RUN/config.yaml" \
  --max_length="$SEQ" --max_steps=10 --per_device_train_batch_size="$BATCH" --output_dir="$RUN/trainer" \
  </dev/null 2>&1 | tee "$RUN/run.log"
python -c "import hashlib,json,sys; r=json.load(open(sys.argv[1])); d=hashlib.sha256(json.dumps(r['batch_digests'],sort_keys=True).encode()).hexdigest(); print('RESULT_1GPU', json.dumps({'seq': int(sys.argv[2]), 'batch': int(sys.argv[3]), 'tokens_per_second_per_gpu': r['tokens_per_second_per_gpu'], 'peak_mem_allocated_gib': r['peak_mem_allocated_gib'], 'step1_loss': r['losses'][0], 'batch_digests_sha256': d}))" "$RUN/recording.json" "$SEQ" "$BATCH"
