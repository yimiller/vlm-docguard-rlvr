#!/usr/bin/env bash
# ==============================================================================
# Step 2: Run on ModelScope AMD MI300X (192GB HBM3, ROCm 7.2) Free Instance
# Exp 1a/1b: LoRA-SFT or Full-Parameter SFT on single 192G card (ROCm SDPA)
#
# Env overrides (for sweep / multi-seed / multi-size queue):
#   BASE_MODEL  (default Qwen/Qwen2.5-VL-7B-Instruct)
#   MODE        full | lora
#   RUN_TAG     optional suffix appended to output dir (e.g. seed123, 3b, 32b)
#   LR / EPOCHS / BATCH / GRAD_ACC / SEED
#   SMOKE_TEST=1  -> 5-step smoke run
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

MODE="${MODE:-full}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"
RUN_TAG="${RUN_TAG:-}"
MAX_PIXELS="${MAX_PIXELS:-602112}"
REPORT_TO="${REPORT_TO:-swanlab}"
SMOKE_TEST="${SMOKE_TEST:-0}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-2}"
BATCH="${BATCH:-8}"
GRAD_ACC="${GRAD_ACC:-4}"
GRAD_CKPT="${GRAD_CKPT:-true}"
DL_WORKERS="${DL_WORKERS:-8}"
OUT_ROOT="${OUT_ROOT:-outputs}"
RESUME_FROM="${RESUME_FROM:-}"
RESUME_ONLY_MODEL="${RESUME_ONLY_MODEL:-true}"
SAVE_STEPS="${SAVE_STEPS:-25}"
SAVE_ONLY_MODEL="${SAVE_ONLY_MODEL:-true}"

export USE_SWIFT_V5=0
export MAX_PIXELS="${MAX_PIXELS}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

SUFFIX="${MODE}"
if [[ -n "${RUN_TAG}" ]]; then
  SUFFIX="${MODE}_${RUN_TAG}"
fi
OUT_DIR="${OUT_ROOT}/sft_${SUFFIX}"
EXTRA_ARGS=()

if [[ "${SMOKE_TEST}" == "1" ]]; then
  echo "[Smoke Test] Running 5 steps to verify ROCm 192G VRAM & pipeline..."
  EXTRA_ARGS+=(--max_steps 5 --save_steps 5 --eval_steps 5)
  OUT_DIR="${OUT_ROOT}/smoke_sft_${SUFFIX}"
elif [[ -f "${OUT_DIR}/.done" ]]; then
  echo "[Skip] ${OUT_DIR} already finished (.done marker exists)."
  exit 0
fi

if [[ -n "${RESUME_FROM}" ]]; then
  EXTRA_ARGS+=(--resume_from_checkpoint "${RESUME_FROM}")
  if [[ "${RESUME_ONLY_MODEL}" == "true" ]]; then
    EXTRA_ARGS+=(--resume_only_model true)
  fi
fi

if [[ "${MODE}" == "lora" ]]; then
  DEFAULT_LR="1e-4"
  TUNER_ARGS=(
    --tuner_type lora
    --lora_rank 32
    --lora_alpha 64
    --target_modules all-linear
    --freeze_vit true
    --freeze_aligner false
  )
else
  DEFAULT_LR="1e-5"
  TUNER_ARGS=(
    --tuner_type full
    --freeze_vit true
    --freeze_aligner false
  )
fi
LR="${LR:-${DEFAULT_LR}}"

echo "[DocGuard SFT] MODE=${MODE} BASE=${BASE_MODEL} LR=${LR} EPOCHS=${EPOCHS} SEED=${SEED} -> ${OUT_DIR}"
swift sft \
  --model "${BASE_MODEL}" \
  --dataset data/processed/sft_train.jsonl \
  --val_dataset data/processed/sft_val.jsonl \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --max_length 4096 \
  --num_train_epochs "${EPOCHS}" \
  --learning_rate "${LR}" \
  --warmup_ratio 0.05 \
  --per_device_train_batch_size "${BATCH}" \
  --gradient_accumulation_steps "${GRAD_ACC}" \
  --gradient_checkpointing "${GRAD_CKPT}" \
  --dataloader_num_workers "${DL_WORKERS}" \
  --logging_steps 5 \
  --eval_steps 100 \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit 1 \
  --save_only_model "${SAVE_ONLY_MODEL}" \
  --seed "${SEED}" \
  --output_dir "${OUT_DIR}" \
  --report_to "${REPORT_TO}" \
  "${TUNER_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"

if [[ "${SMOKE_TEST}" == "0" ]]; then
  if [[ "${MODE}" == "lora" ]]; then
    LATEST_CKPT="$(ls -td "${OUT_DIR}"/v*/checkpoint-* | head -n 1)"
    echo "[DocGuard SFT] Merging LoRA adapter from ${LATEST_CKPT}..."
    swift export --adapters "${LATEST_CKPT}" --merge_lora true --output_dir "${OUT_DIR}_merged"
  fi
  touch "${OUT_DIR}/.done"
fi
