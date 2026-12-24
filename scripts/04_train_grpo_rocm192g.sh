#!/usr/bin/env bash
# ==============================================================================
# Step 4: Run on ModelScope AMD MI300X (192GB HBM3, ROCm 7.2) Free Instance
# Exp 3: Full-Parameter Online GRPO with 4D Multimodal Verifiable Rewards (RLVR)
#
# Supports 3 built-in ablation configurations via ABLATION env var:
#   ABLATION=full_4d   -> 0.20 Format + 0.40 Field-F1 + 0.30 BBox-GIoU + 0.10 Length (Main)
#   ABLATION=no_giou   -> 0.20 Format + 0.70 Field-F1 + 0.00 BBox-GIoU + 0.10 Length (Ablation 1)
#   ABLATION=no_length -> 0.20 Format + 0.45 Field-F1 + 0.35 BBox-GIoU + 0.00 Length (Ablation 2)
#
# Usage:
#   SMOKE_TEST=1 ABLATION=full_4d bash scripts/04_train_grpo_rocm192g.sh
#   ABLATION=full_4d bash scripts/04_train_grpo_rocm192g.sh
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -z "${SFT_CKPT:-}" ]]; then
  SFT_CKPT="$(ls -td outputs/sft_full/v*/checkpoint-* 2>/dev/null | head -n 1 || true)"
fi
SFT_CKPT="${SFT_CKPT:-Qwen/Qwen2.5-VL-7B-Instruct}"

ABLATION="${ABLATION:-full_4d}"
REPORT_TO="${REPORT_TO:-swanlab}"
SMOKE_TEST="${SMOKE_TEST:-0}"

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

# Auto-detect whether ROCm vLLM is installed & healthy; fallback cleanly to PyTorch SDPA generation
USE_VLLM="${USE_VLLM:-auto}"
VLLM_ARGS=()
if [[ "${USE_VLLM}" == "auto" ]]; then
  if python -c "import vllm" >/dev/null 2>&1; then
    echo "[DocGuard GRPO] Detected vLLM in ROCm environment -> enabling colocate rollout."
    VLLM_ARGS=(--use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization 0.35)
  else
    echo "[DocGuard GRPO] vLLM not installed -> using MI300X 192G native PyTorch SDPA batched generation."
    VLLM_ARGS=(--use_vllm false)
  fi
elif [[ "${USE_VLLM}" == "true" ]]; then
  VLLM_ARGS=(--use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization 0.35)
else
  VLLM_ARGS=(--use_vllm false)
fi

OUT_DIR="outputs/grpo_${ABLATION}"
EXTRA_ARGS=()
if [[ "${SMOKE_TEST}" == "1" ]]; then
  EXTRA_ARGS+=(--max_steps 5 --save_steps 5 --eval_steps 5)
  OUT_DIR="outputs/smoke_grpo_${ABLATION}"
fi

export USE_SWIFT_V5=0
export MAX_PIXELS="${MAX_PIXELS:-602112}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

echo "[DocGuard GRPO] Launching ABLATION=${ABLATION} (weights: ${REWARD_WEIGHTS[*]}) from ${SFT_CKPT}"
swift rlhf \
  --rlhf_type grpo \
  --model "${SFT_CKPT}" \
  --external_plugins "${PROJECT_ROOT}/src/docguard/swift_plugin.py" \
  --reward_funcs docguard_format docguard_field_f1 docguard_bbox_iou docguard_length_reg \
  --reward_weights "${REWARD_WEIGHTS[@]}" \
  --dataset data/processed/grpo_train.jsonl \
  --val_dataset data/processed/grpo_val.jsonl \
  --tuner_type full \
  --freeze_vit true \
  --freeze_aligner false \
  --torch_dtype bfloat16 \
  --attn_impl sdpa \
  --num_generations 8 \
  --max_completion_length 768 \
  --temperature 0.9 \
  --beta 0.005 \
  --max_grad_norm 0.5 \
  --num_train_epochs 1 \
  --per_device_train_batch_size 8 \
  --gradient_accumulation_steps 4 \
  --learning_rate 1e-6 \
  --warmup_ratio 0.03 \
  --gradient_checkpointing true \
  --dataloader_num_workers 4 \
  --log_completions true \
  --logging_steps 1 \
  --eval_steps 50 \
  --save_steps 50 \
  --save_total_limit 1 \
  --save_only_model true \
  --output_dir "${OUT_DIR}" \
  --report_to "${REPORT_TO}" \
  "${VLLM_ARGS[@]}" \
  "${EXTRA_ARGS[@]}"
