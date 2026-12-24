#!/usr/bin/env bash
# ==============================================================================
# Step 3: Run on ModelScope AMD MI300X (192GB HBM3, ROCm 7.2) Free Instance
# Exp 2: Full-Parameter Offline DPO Alignment on Hard-Negative Preference Pairs
#
# Usage:
#   SFT_CKPT=outputs/sft_full/v0-.../checkpoint-xxx bash scripts/03_train_dpo_rocm192g.sh
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -z "${SFT_CKPT:-}" ]]; then
  SFT_CKPT="$(ls -td outputs/sft_full/v*/checkpoint-* 2>/dev/null | head -n 1 || true)"
fi
SFT_CKPT="${SFT_CKPT:-Qwen/Qwen2.5-VL-7B-Instruct}"

REPORT_TO="${REPORT_TO:-swanlab}"
SMOKE_TEST="${SMOKE_TEST:-0}"
OUT_DIR="outputs/dpo_full"
EXTRA_ARGS=()

if [[ "${SMOKE_TEST}" == "1" ]]; then
  EXTRA_ARGS+=(--max_steps 5 --save_steps 5 --eval_steps 5)
  OUT_DIR="outputs/smoke_dpo_full"
fi

export USE_SWIFT_V5=0
export MAX_PIXELS="${MAX_PIXELS:-602112}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

echo "[DocGuard DPO] Starting Full-DPO from cold-start checkpoint: ${SFT_CKPT}"
swift rlhf \
  --rlhf_type dpo \
  --model "${SFT_CKPT}" \
  --dataset data/processed/dpo_train.jsonl \
  --val_dataset data/processed/dpo_val.jsonl \
  --tuner_type full \
  --freeze_vit true \
  --freeze_aligner false \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --beta 0.1 \
  --rpo_alpha 0.1 \
  --max_length 4096 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-7 \
  --warmup_ratio 0.05 \
  --gradient_checkpointing true \
  --dataloader_num_workers 4 \
  --logging_steps 5 \
  --eval_steps 50 \
  --save_steps 50 \
  --save_total_limit 1 \
  --save_only_model true \
  --output_dir "${OUT_DIR}" \
  --report_to "${REPORT_TO}" \
  "${EXTRA_ARGS[@]}"
