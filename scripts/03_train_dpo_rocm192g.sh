#!/usr/bin/env bash
# ==============================================================================
# Step 3: Run on ModelScope AMD MI300X (192GB HBM3, ROCm 7.2) Free Instance
# Exp 2: Full-Parameter Offline DPO Alignment on Hard-Negative Preference Pairs
#
# Env overrides:
#   SFT_CKPT     checkpoint directory (or HF/ModelScope model id)
#   RUN_TAG      optional suffix appended to output dir (e.g. random_neg, 32b_lora)
#   DPO_DATASET  default data/processed/dpo_train.jsonl
#   TUNER        full (default) | lora
#   LR / BETA / EPOCHS / BATCH / GRAD_ACC / SEED
#   SMOKE_TEST=1 -> 5-step smoke run
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -z "${SFT_CKPT:-}" ]]; then
  SFT_CKPT="$(ls -td outputs/sft_full/v*/checkpoint-* 2>/dev/null | head -n 1 || true)"
fi
SFT_CKPT="${SFT_CKPT:-Qwen/Qwen2.5-VL-7B-Instruct}"

RUN_TAG="${RUN_TAG:-}"
DPO_DATASET="${DPO_DATASET:-data/processed/dpo_train.jsonl}"
DPO_VAL="${DPO_VAL:-data/processed/dpo_val.jsonl}"
TUNER="${TUNER:-full}"
REPORT_TO="${REPORT_TO:-swanlab}"
SMOKE_TEST="${SMOKE_TEST:-0}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-1}"
BATCH="${BATCH:-4}"
GRAD_ACC="${GRAD_ACC:-8}"
LR="${LR:-5e-7}"
BETA="${BETA:-0.1}"
GRAD_CKPT="${GRAD_CKPT:-true}"
DL_WORKERS="${DL_WORKERS:-8}"
OUT_ROOT="${OUT_ROOT:-outputs}"
RESUME_FROM="${RESUME_FROM:-}"
RESUME_ONLY_MODEL="${RESUME_ONLY_MODEL:-true}"
SAVE_STEPS="${SAVE_STEPS:-25}"
SAVE_ONLY_MODEL="${SAVE_ONLY_MODEL:-true}"

SUFFIX="${TUNER}"
if [[ -n "${RUN_TAG}" ]]; then
  SUFFIX="${TUNER}_${RUN_TAG}"
fi
OUT_DIR="${OUT_ROOT}/dpo_${SUFFIX}"
EXTRA_ARGS=()

if [[ "${SMOKE_TEST}" == "1" ]]; then
  EXTRA_ARGS+=(--max_steps 5 --save_steps 5 --eval_steps 5)
  OUT_DIR="${OUT_ROOT}/smoke_dpo_${SUFFIX}"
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

if [[ "${TUNER}" == "lora" ]]; then
  TUNER_ARGS=(
    --tuner_type lora
    --lora_rank 32
    --lora_alpha 64
    --target_modules all-linear
  )
else
  TUNER_ARGS=(--tuner_type full)
fi

export USE_SWIFT_V5=0
export MAX_PIXELS="${MAX_PIXELS:-602112}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

echo "[DocGuard DPO] Starting ${TUNER} DPO from ${SFT_CKPT} on ${DPO_DATASET} -> ${OUT_DIR}"
swift rlhf \
  --rlhf_type dpo \
  --model "${SFT_CKPT}" \
  --dataset "${DPO_DATASET}" \
  --val_dataset "${DPO_VAL}" \
  "${TUNER_ARGS[@]}" \
  --freeze_vit true \
  --freeze_aligner false \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --beta "${BETA}" \
  --rpo_alpha 0.1 \
  --max_length 4096 \
  --num_train_epochs "${EPOCHS}" \
  --per_device_train_batch_size "${BATCH}" \
  --gradient_accumulation_steps "${GRAD_ACC}" \
  --learning_rate "${LR}" \
  --warmup_ratio 0.05 \
  --gradient_checkpointing "${GRAD_CKPT}" \
  --dataloader_num_workers "${DL_WORKERS}" \
  --logging_steps 5 \
  --eval_steps 50 \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit 1 \
  --save_only_model "${SAVE_ONLY_MODEL}" \
  --seed "${SEED}" \
  --output_dir "${OUT_DIR}" \
  --report_to "${REPORT_TO}" \
  "${EXTRA_ARGS[@]}"

if [[ "${SMOKE_TEST}" == "0" ]]; then
  if [[ "${TUNER}" == "lora" ]]; then
    LATEST_CKPT="$(ls -td "${OUT_DIR}"/v*/checkpoint-* | head -n 1)"
    swift export --adapters "${LATEST_CKPT}" --merge_lora true --output_dir "${OUT_DIR}_merged"
  fi
  touch "${OUT_DIR}/.done"
fi
