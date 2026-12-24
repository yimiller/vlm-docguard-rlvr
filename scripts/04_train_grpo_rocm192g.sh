#!/usr/bin/env bash
# ==============================================================================
# Step 4: Run on ModelScope AMD MI300X (192GB HBM3, ROCm 7.2) Free Instance
# Exp 3: Online GRPO with 4D Multimodal Verifiable Rewards (RLVR)
#
# ABLATION options:
#   full_4d   -> 0.20 Format + 0.40 Field-F1 + 0.30 BBox-GIoU + 0.10 Length (Main)
#   no_giou   -> 0.20 Format + 0.70 Field-F1 + 0.00 BBox-GIoU + 0.10 Length
#   no_length -> 0.20 Format + 0.45 Field-F1 + 0.35 BBox-GIoU + 0.00 Length
#
# Env overrides:
#   SFT_CKPT / RUN_TAG / TUNER (full|lora) / G (num_generations) / SEED
#   LR / KL_BETA / TEMPERATURE / EPOCHS / BATCH / GRAD_ACC
#   USE_VLLM (auto|true|false) / SMOKE_TEST=1
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -z "${SFT_CKPT:-}" ]]; then
  SFT_CKPT="$(ls -td outputs/sft_full/v*/checkpoint-* 2>/dev/null | head -n 1 || true)"
fi
SFT_CKPT="${SFT_CKPT:-Qwen/Qwen2.5-VL-7B-Instruct}"

GRPO_TRAIN="${GRPO_TRAIN:-data/processed/grpo_train.jsonl}"
GRPO_VAL="${GRPO_VAL:-data/processed/grpo_val.jsonl}"
EVAL_BATCH="${EVAL_BATCH:-}"   # defaults to G (global eval batch must be divisible by num_generations_eval)
ABLATION="${ABLATION:-full_4d}"
RUN_TAG="${RUN_TAG:-}"
TUNER="${TUNER:-full}"
REPORT_TO="${REPORT_TO:-swanlab}"
SMOKE_TEST="${SMOKE_TEST:-0}"
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-1}"
G="${G:-8}"
BATCH="${BATCH:-8}"
GRAD_ACC="${GRAD_ACC:-4}"
LR="${LR:-1e-6}"
KL_BETA="${KL_BETA:-0.005}"
TEMPERATURE="${TEMPERATURE:-0.9}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-768}"
GRAD_CKPT="${GRAD_CKPT:-true}"
DL_WORKERS="${DL_WORKERS:-8}"
OUT_ROOT="${OUT_ROOT:-outputs}"
RESUME_FROM="${RESUME_FROM:-}"
RESUME_ONLY_MODEL="${RESUME_ONLY_MODEL:-true}"
SAVE_STEPS="${SAVE_STEPS:-50}"
SAVE_ONLY_MODEL="${SAVE_ONLY_MODEL:-true}"

case "${ABLATION}" in
  full_4d)
    REWARD_WEIGHTS=(0.20 0.40 0.30 0.10)
    ;;
  no_giou)
    REWARD_WEIGHTS=(0.20 0.70 0.00 0.10)
    ;;
  no_length)
    REWARD_WEIGHTS=(0.20 0.45 0.35 0.00)
    ;;
  *)
    echo "Unknown ABLATION=${ABLATION}. Choose full_4d | no_giou | no_length"
    exit 1
    ;;
esac

# Auto-detect whether ROCm vLLM is installed; fallback cleanly to PyTorch SDPA generation
USE_VLLM="${USE_VLLM:-auto}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.25}"   # 0.25 * 192G = 48G rollout engine; safer alongside Full-GRPO states
VLLM_ARGS=()
if [[ "${USE_VLLM}" == "auto" ]]; then
  if python -c "import vllm" >/dev/null 2>&1; then
    echo "[DocGuard GRPO] Detected vLLM in ROCm environment -> enabling colocate rollout (mem_util=${VLLM_GPU_MEM_UTIL})."
    VLLM_ARGS=(--use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization "${VLLM_GPU_MEM_UTIL}")
  else
    echo "[DocGuard GRPO] vLLM not installed -> using MI300X 192G native PyTorch SDPA batched generation."
    VLLM_ARGS=(--use_vllm false)
  fi
elif [[ "${USE_VLLM}" == "true" ]]; then
  VLLM_ARGS=(--use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization "${VLLM_GPU_MEM_UTIL}")
else
  VLLM_ARGS=(--use_vllm false)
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

SUFFIX="${ABLATION}"
if [[ -n "${RUN_TAG}" ]]; then
  SUFFIX="${ABLATION}_${RUN_TAG}"
fi
OUT_DIR="${OUT_ROOT}/grpo_${SUFFIX}"
EXTRA_ARGS=()
EVAL_BATCH="${EVAL_BATCH:-${G}}"
VAL_ARGS=(--val_dataset "${GRPO_VAL}")
if [[ "${SMOKE_TEST}" == "1" ]]; then
  # Skip validation during smoke test so 5 steps stay fast and deterministic.
  EXTRA_ARGS+=(--max_steps 5 --save_steps 5)
  VAL_ARGS=()
  OUT_DIR="${OUT_ROOT}/smoke_grpo_${SUFFIX}"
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

export USE_SWIFT_V5=0
export MAX_PIXELS="${MAX_PIXELS:-602112}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

echo "[DocGuard GRPO] ABLATION=${ABLATION} TUNER=${TUNER} G=${G} SEED=${SEED} (weights: ${REWARD_WEIGHTS[*]}) -> ${OUT_DIR}"
swift rlhf \
  --rlhf_type grpo \
  --model "${SFT_CKPT}" \
  --external_plugins "${PROJECT_ROOT}/src/docguard/swift_plugin.py" \
  --reward_funcs docguard_format docguard_field_f1 docguard_bbox_iou docguard_length_reg \
  --reward_weights "${REWARD_WEIGHTS[@]}" \
  --dataset "${GRPO_TRAIN}" \
  "${VAL_ARGS[@]}" \
  "${TUNER_ARGS[@]}" \
  --freeze_vit true \
  --freeze_aligner false \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --num_generations "${G}" \
  --max_completion_length "${MAX_COMPLETION_LENGTH}" \
  --temperature "${TEMPERATURE}" \
  --beta "${KL_BETA}" \
  --max_grad_norm 0.5 \
  --num_train_epochs "${EPOCHS}" \
  --per_device_train_batch_size "${BATCH}" \
  --per_device_eval_batch_size "${EVAL_BATCH}" \
  --gradient_accumulation_steps "${GRAD_ACC}" \
  --learning_rate "${LR}" \
  --warmup_ratio 0.03 \
  --gradient_checkpointing "${GRAD_CKPT}" \
  --dataloader_num_workers "${DL_WORKERS}" \
  --log_completions true \
  --logging_steps 1 \
  --eval_steps 50 \
  --save_steps "${SAVE_STEPS}" \
  --save_total_limit 1 \
  --save_only_model "${SAVE_ONLY_MODEL}" \
  --seed "${SEED}" \
  --output_dir "${OUT_DIR}" \
  --report_to "${REPORT_TO}" \
  "${VLLM_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"

if [[ "${SMOKE_TEST}" == "0" ]]; then
  if [[ "${TUNER}" == "lora" ]]; then
    LATEST_CKPT="$(ls -td "${OUT_DIR}"/v*/checkpoint-* | head -n 1)"
    swift export --adapters "${LATEST_CKPT}" --merge_lora true --output_dir "${OUT_DIR}_merged"
  fi
  touch "${OUT_DIR}/.done"
fi
