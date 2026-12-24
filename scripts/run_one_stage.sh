#!/usr/bin/env bash
# ==============================================================================
# One-stage-per-session runner with automatic checkpoint resume for ModelScope
# free instances (10h/session hard cap, idle auto-shutdown, ephemeral container).
#
# Usage (each GPU session):
#   source /mnt/workspace/venv_docguard/bin/activate   # persistent venv
#   cd /mnt/workspace/vlm-docguard-rlvr
#   export MODEL_DIR=/path/to/local/Qwen2.5-VL-7B-Instruct
#   bash scripts/run_one_stage.sh auto                  # next unfinished stage
#   bash scripts/run_one_stage.sh grpo_full_4d          # or a specific stage
#
# Stages: lora_sft -> full_sft -> dpo -> grpo_no_giou -> grpo_no_length -> grpo_full_4d
# Completed stages are marked in outputs/state/<stage>.done (persistent disk).
# If a stage was interrupted, the latest checkpoint under its output dir is
# auto-detected and passed as RESUME_FROM (resume_only_model=true since
# scripts save model weights only).
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

unset MODELSCOPE_API_TOKEN
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-/mnt/workspace/modelscope_cache}"
export USE_SWIFT_V5=0
export MAX_PIXELS="${MAX_PIXELS:-602112}"
export GRAD_CKPT="${GRAD_CKPT:-true}"
export SAVE_STEPS="${SAVE_STEPS:-25}"
export SAVE_ONLY_MODEL="${SAVE_ONLY_MODEL:-true}"
export RESUME_ONLY_MODEL="${RESUME_ONLY_MODEL:-true}"
export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-expandable_segments:True}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export REPORT_TO="${REPORT_TO:-none}"
export USE_VLLM="${USE_VLLM:-true}"
export VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.30}"
export MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-512}"
export GRPO_TRAIN="${GRPO_TRAIN:-data/processed/grpo_train_1200.jsonl}"
export GRPO_VAL="${GRPO_VAL:-data/processed/grpo_val_16.jsonl}"
export MODEL_DIR="${MODEL_DIR:-/mnt/workspace/.cache/modelscope/models/Qwen--Qwen2.5-VL-7B-Instruct/snapshots/master}"

[[ -f "${MODEL_DIR}/config.json" ]] || { echo "[ERROR] bad MODEL_DIR (no config.json): ${MODEL_DIR}"; exit 1; }

mkdir -p data/processed outputs/state
head -n 1200 data/processed/grpo_train.jsonl > data/processed/grpo_train_1200.jsonl
head -n 16   data/processed/grpo_val.jsonl   > data/processed/grpo_val_16.jsonl

latest_ckpt() { ls -td "$1"/v*/checkpoint-* 2>/dev/null | head -n 1 || true; }

stage_out_dir() {
  case "$1" in
    lora_sft)       echo "outputs/sft_lora_7b" ;;
    full_sft)       echo "outputs/sft_full" ;;
    dpo)            echo "outputs/dpo_full_hard" ;;
    grpo_no_giou)   echo "outputs/grpo_no_giou" ;;
    grpo_no_length) echo "outputs/grpo_no_length" ;;
    grpo_full_4d)   echo "outputs/grpo_full_4d" ;;
  esac
}

stages=(lora_sft full_sft dpo grpo_no_giou grpo_no_length grpo_full_4d)
target="${1:-auto}"
if [[ "${target}" == "auto" ]]; then
  target=""
  for s in "${stages[@]}"; do
    if [[ ! -f "outputs/state/${s}.done" ]]; then
      target="${s}"
      break
    fi
  done
  if [[ -z "${target}" ]]; then
    echo "[ALL DONE] All stages completed: ${stages[*]}"
    exit 0
  fi
fi

if [[ -f "outputs/state/${target}.done" ]]; then
  echo "[Skip] ${target} already done (.done exists)."
  exit 0
fi

OUT_DIR="$(stage_out_dir "${target}")"
CKPT="$(latest_ckpt "${OUT_DIR}")"
if [[ -n "${CKPT}" ]]; then
  export RESUME_FROM="${RESUME_FROM:-${CKPT}}"
  echo "[$(date '+%F %T')] Auto-resume stage=${target} from ${RESUME_FROM} (resume_only_model=${RESUME_ONLY_MODEL})"
else
  unset RESUME_FROM || true
  echo "[$(date '+%F %T')] Fresh start stage=${target} (no checkpoint under ${OUT_DIR})"
fi

echo "[$(date '+%F %T')] Running stage: ${target}"

case "${target}" in
  lora_sft)
    MODE=lora RUN_TAG=7b EPOCHS=1 BASE_MODEL="${MODEL_DIR}" bash scripts/02_train_sft_rocm192g.sh
    ;;
  full_sft)
    MODE=full EPOCHS=1 BASE_MODEL="${MODEL_DIR}" bash scripts/02_train_sft_rocm192g.sh
    ;;
  dpo)
    SFT_CKPT="$(latest_ckpt outputs/sft_full)"
    [[ -n "${SFT_CKPT}" ]] || { echo "[ERROR] no sft_full checkpoint found"; exit 1; }
    SFT_CKPT="${SFT_CKPT}" RUN_TAG=hard BATCH=2 GRAD_ACC=16 bash scripts/03_train_dpo_rocm192g.sh
    ;;
  grpo_no_giou|grpo_no_length|grpo_full_4d)
    SFT_CKPT="$(latest_ckpt outputs/sft_full)"
    [[ -n "${SFT_CKPT}" ]] || { echo "[ERROR] no sft_full checkpoint found"; exit 1; }
    case "${target}" in
      grpo_no_giou)   ab="no_giou" ;;
      grpo_no_length) ab="no_length" ;;
      grpo_full_4d)   ab="full_4d" ;;
    esac
    SFT_CKPT="${SFT_CKPT}" ABLATION="${ab}" bash scripts/04_train_grpo_rocm192g.sh
    ;;
  *)
    echo "[ERROR] unknown stage: ${target}"; exit 1 ;;
esac

touch "outputs/state/${target}.done"
echo "[$(date '+%F %T')] DONE stage=${target}"
echo "Close this GPU instance now; restart it later and run scripts/run_one_stage.sh auto again."
