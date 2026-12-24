#!/usr/bin/env bash
# ==============================================================================
# Step 2: Run on ModelScope AMD MI300X (192GB HBM3, ROCm 7.2) Free Instance
# Trains Exp 1a (LoRA-SFT) or Exp 1b (7B Full-Parameter SFT on single 192G card)
#
# Usage:
#   # 3-minute smoke test first (5 steps):
#   SMOKE_TEST=1 MODE=full bash scripts/02_train_sft_rocm192g.sh
#
#   # Full training:
#   MODE=lora bash scripts/02_train_sft_rocm192g.sh
#   MODE=full bash scripts/02_train_sft_rocm192g.sh
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

MODE="${MODE:-full}"                       # "full" (Exp 1b) or "lora" (Exp 1a)
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
MAX_PIXELS="${MAX_PIXELS:-602112}"         # 768 * 28 * 28: crisp OCR without token explosion
REPORT_TO="${REPORT_TO:-swanlab}"          # Set REPORT_TO=none if offline
SMOKE_TEST="${SMOKE_TEST:-0}"

export USE_SWIFT_V5=0
export MAX_PIXELS="${MAX_PIXELS}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

OUT_DIR="outputs/sft_${MODE}"
EXTRA_ARGS=()

if [[ "${SMOKE_TEST}" == "1" ]]; then
  echo "[Smoke Test] Running 5 steps to verify ROCm 192G VRAM & pipeline..."
  EXTRA_ARGS+=(--max_steps 5 --save_steps 5 --eval_steps 5)
  OUT_DIR="outputs/smoke_sft_${MODE}"
fi

if [[ "${MODE}" == "lora" ]]; then
  TUNER_ARGS=(
    --tuner_type lora
    --lora_rank 32
    --lora_alpha 64
    --target_modules all-linear
    --freeze_vit true
    --freeze_aligner false
    --learning_rate 1e-4
    --per_device_train_batch_size 8
    --gradient_accumulation_steps 4
  )
else
  # Single-card 192GB MI300X swallows 7B Full-Parameter SFT (~96GB) with zero cross-GPU overhead!
  TUNER_ARGS=(
    --tuner_type full
    --freeze_vit true
    --freeze_aligner false
    --learning_rate 1e-5
    --per_device_train_batch_size 8
    --gradient_accumulation_steps 4
  )
fi

echo "[DocGuard SFT] Launching MODE=${MODE} on ${BASE_MODEL} -> ${OUT_DIR}"
swift sft \
  --model "${BASE_MODEL}" \
  --dataset data/processed/sft_train.jsonl \
  --val_dataset data/processed/sft_val.jsonl \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --max_length 4096 \
  --num_train_epochs 2 \
  --warmup_ratio 0.05 \
  --gradient_checkpointing true \
  --dataloader_num_workers 4 \
  --logging_steps 5 \
  --eval_steps 100 \
  --save_steps 100 \
  --save_total_limit 1 \
  --save_only_model true \
  --output_dir "${OUT_DIR}" \
  --report_to "${REPORT_TO}" \
  "${TUNER_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"

if [[ "${MODE}" == "lora" && "${SMOKE_TEST}" == "0" ]]; then
  LATEST_CKPT="$(ls -td "${OUT_DIR}"/v*/checkpoint-* | head -n 1)"
  echo "[DocGuard SFT] Merging LoRA adapter from ${LATEST_CKPT}..."
  swift export --adapters "${LATEST_CKPT}" --merge_lora true --output_dir "${OUT_DIR}_merged"
fi
