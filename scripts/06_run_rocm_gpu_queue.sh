#!/usr/bin/env bash
# ==============================================================================
# Squeeze-Every-Drop Experiment Queue for ModelScope AMD 192G (ROCm 7.2)
# Runs tiered experiments sequentially overnight, skips completed runs, logs wall time,
# and optionally uploads each checkpoint to ModelScope Hub then frees local disk.
#
# Usage:
#   export MODELSCOPE_API_TOKEN="your_ms_token"    # optional: auto-backup + disk cleanup
#   TIER=1 bash scripts/06_run_rocm_gpu_queue.sh   # core 6 runs (~22h)
#   TIER=2 bash scripts/06_run_rocm_gpu_queue.sh   # depth runs (~22h): DPO random-neg + G=16 + seed repeat
#   TIER=3 bash scripts/06_run_rocm_gpu_queue.sh   # capacity/routing (~26h): 3B full, optional 32B LoRA
#   TIER=all ENABLE_32B=1 bash scripts/06_run_rocm_gpu_queue.sh
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

TIER="${TIER:-1}"
ENABLE_32B="${ENABLE_32B:-0}"
CLEAN_LOCAL="${CLEAN_LOCAL:-0}"
SFT_EPOCHS="${SFT_EPOCHS:-1}"
GRPO_SAMPLES="${GRPO_SAMPLES:-1200}"
GRPO_VAL_SAMPLES="${GRPO_VAL_SAMPLES:-16}"
export USE_SWIFT_V5=0
export USE_VLLM="${USE_VLLM:-true}"
export VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.35}"
export GRAD_CKPT="${GRAD_CKPT:-true}"
export MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-512}"

mkdir -p "${PROJECT_ROOT}/data/processed"
GTRAIN_PATH="${PROJECT_ROOT}/data/processed/grpo_train_${GRPO_SAMPLES}.jsonl"
GVAL_PATH="${PROJECT_ROOT}/data/processed/grpo_val_${GRPO_VAL_SAMPLES}.jsonl"
head -n "${GRPO_SAMPLES}" data/processed/grpo_train.jsonl > "${GTRAIN_PATH}"
head -n "${GRPO_VAL_SAMPLES}" data/processed/grpo_val.jsonl > "${GVAL_PATH}"

TIME_LOG="${PROJECT_ROOT}/outputs/rocm_queue_times.log"
mkdir -p "${PROJECT_ROOT}/outputs"
touch "${TIME_LOG}"

log_time() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${TIME_LOG}"
}

latest_ckpt() {
  local out_dir="$1"
  ls -td "${out_dir}"/v*/checkpoint-* 2>/dev/null | head -n 1 || true
}

push_and_clean() {
  local out_dir="$1"
  local repo_id="$2"
  local ckpt
  ckpt="$(latest_ckpt "${out_dir}")"
  if [[ -z "${ckpt}" ]]; then
    log_time "[Warn] No checkpoint found under ${out_dir}, skip push."
    return 0
  fi
  local push_token="${MODELSCOPE_PUSH_TOKEN:-${MODELSCOPE_API_TOKEN:-}}"
  if [[ -n "${push_token}" ]]; then
    log_time "[Push] ${ckpt} -> ${repo_id}"
    if python scripts/push_to_modelscope.py --checkpoint-dir "${ckpt}" --repo-id "${repo_id}" --token "${push_token}" --private; then
      if [[ "${CLEAN_LOCAL}" == "1" ]]; then
        log_time "[Cleanup] Removing heavy local weights under ${out_dir}/v*"
        rm -rf "${out_dir}"/v*
      else
        log_time "[Keep] Keeping local ckpt at ${ckpt} (CLEAN_LOCAL=0, shared disk has space)"
      fi
    else
      log_time "[Warn] ModelScope push failed; keeping local ckpt at ${ckpt}"
    fi
  else
    log_time "[Info] MODELSCOPE_PUSH_TOKEN/MODELSCOPE_API_TOKEN not set; skipping push/cleanup for ${ckpt}"
  fi
}

run_timed() {
  local label="$1"
  shift
  local t0
  t0=$(date +%s)
  log_time ">>> START ${label}"
  "$@" || {
    log_time "!!! FAILED ${label} (exit=$?)"
    return 1
  }
  local t1 dt
  t1=$(date +%s)
  dt=$((t1 - t0))
  log_time "<<< DONE ${label} in $((dt / 60))m $((dt % 60))s"
}

tier1() {
  # --- Exp 1a: 7B LoRA-SFT (1 epoch) ---
  run_timed "Exp1a_LoRA_SFT_7B" env MODE=lora RUN_TAG=7b EPOCHS="${SFT_EPOCHS}" \
    bash scripts/02_train_sft_rocm192g.sh
  push_and_clean "${PROJECT_ROOT}/outputs/sft_lora_7b" "fanyib/Qwen2.5-VL-7B-DocGuard-LoRA-SFT"

  # --- Exp 1b: 7B Full-SFT cold start (1 epoch) ---
  run_timed "Exp1b_Full_SFT_7B" env MODE=full EPOCHS="${SFT_EPOCHS}" \
    bash scripts/02_train_sft_rocm192g.sh
  push_and_clean "${PROJECT_ROOT}/outputs/sft_full" "fanyib/Qwen2.5-VL-7B-DocGuard-SFT" || true
  local sft_7b
  sft_7b="$(latest_ckpt "${PROJECT_ROOT}/outputs/sft_full")"
  log_time "7B Full-SFT checkpoint: ${sft_7b}"

  # --- Exp 2: 7B Full-DPO hard negatives (1 epoch) ---
  run_timed "Exp2_Full_DPO_hardneg_7B" env SFT_CKPT="${sft_7b}" RUN_TAG=hard \
    bash scripts/03_train_dpo_rocm192g.sh
  push_and_clean "${PROJECT_ROOT}/outputs/dpo_full_hard" "fanyib/Qwen2.5-VL-7B-DocGuard-DPO-HardNeg"

  # --- Exp 3a: GRPO w/o GIoU ablation ---
  run_timed "Exp3a_GRPO_no_giou_7B" env SFT_CKPT="${sft_7b}" ABLATION=no_giou \
    GRPO_TRAIN="${GTRAIN_PATH}" GRPO_VAL="${GVAL_PATH}" bash scripts/04_train_grpo_rocm192g.sh
  push_and_clean "${PROJECT_ROOT}/outputs/grpo_no_giou" "fanyib/Qwen2.5-VL-7B-DocGuard-GRPO-NoGIoU"

  # --- Exp 3b: GRPO w/o Length-Reg ablation ---
  run_timed "Exp3b_GRPO_no_length_7B" env SFT_CKPT="${sft_7b}" ABLATION=no_length \
    GRPO_TRAIN="${GTRAIN_PATH}" GRPO_VAL="${GVAL_PATH}" bash scripts/04_train_grpo_rocm192g.sh
  push_and_clean "${PROJECT_ROOT}/outputs/grpo_no_length" "fanyib/Qwen2.5-VL-7B-DocGuard-GRPO-NoLength"

  # --- Exp 3c: GRPO full 4D-RLVR main run ---
  run_timed "Exp3c_GRPO_full_4d_7B" env SFT_CKPT="${sft_7b}" ABLATION=full_4d \
    GRPO_TRAIN="${GTRAIN_PATH}" GRPO_VAL="${GVAL_PATH}" bash scripts/04_train_grpo_rocm192g.sh
  push_and_clean "${PROJECT_ROOT}/outputs/grpo_full_4d" "fanyib/Qwen2.5-VL-7B-DocGuard-RLVR-4D"
}

tier2() {
  local sft_7b
  sft_7b="$(latest_ckpt "${PROJECT_ROOT}/outputs/sft_full")"
  if [[ -z "${sft_7b}" ]]; then
    log_time "[Error] Exp1b Full-SFT checkpoint missing; run TIER=1 first (and keep sft_full on disk)."
    exit 1
  fi

  run_timed "Exp2b_Full_DPO_randomneg_7B" env SFT_CKPT="${sft_7b}" RUN_TAG=random \
    DPO_DATASET=data/processed/dpo_train_random.jsonl bash scripts/03_train_dpo_rocm192g.sh
  push_and_clean "${PROJECT_ROOT}/outputs/dpo_full_random" "fanyib/Qwen2.5-VL-7B-DocGuard-DPO-RandomNeg"

  run_timed "Exp3d_GRPO_full_4d_G16_7B" env SFT_CKPT="${sft_7b}" ABLATION=full_4d G=16 RUN_TAG=g16 \
    GRPO_TRAIN="${GTRAIN_PATH}" GRPO_VAL="${GVAL_PATH}" bash scripts/04_train_grpo_rocm192g.sh
  push_and_clean "${PROJECT_ROOT}/outputs/grpo_full_4d_g16" "fanyib/Qwen2.5-VL-7B-DocGuard-GRPO-G16"

  run_timed "Exp3e_GRPO_full_4d_seed123_7B" env SFT_CKPT="${sft_7b}" ABLATION=full_4d SEED=123 RUN_TAG=seed123 \
    GRPO_TRAIN="${GTRAIN_PATH}" GRPO_VAL="${GVAL_PATH}" bash scripts/04_train_grpo_rocm192g.sh
  push_and_clean "${PROJECT_ROOT}/outputs/grpo_full_4d_seed123" "fanyib/Qwen2.5-VL-7B-DocGuard-GRPO-Seed123"
}

tier3() {
  run_timed "Exp1c_Full_SFT_3B" env BASE_MODEL=Qwen/Qwen2.5-VL-3B-Instruct MODE=full RUN_TAG=3b \
    EPOCHS="${SFT_EPOCHS}" bash scripts/02_train_sft_rocm192g.sh
  local sft_3b
  sft_3b="$(latest_ckpt "${PROJECT_ROOT}/outputs/sft_full_3b")"
  if [[ -n "${sft_3b}" ]]; then
    run_timed "Exp3f_Full_GRPO_3B" env SFT_CKPT="${sft_3b}" ABLATION=full_4d RUN_TAG=3b \
      EPOCHS=1 GRPO_TRAIN="${GTRAIN_PATH}" GRPO_VAL="${GVAL_PATH}" bash scripts/04_train_grpo_rocm192g.sh
    push_and_clean "${PROJECT_ROOT}/outputs/grpo_full_4d_3b" "fanyib/Qwen2.5-VL-3B-DocGuard-GRPO-4D"
  fi

  if [[ "${ENABLE_32B}" == "1" ]]; then
    run_timed "Exp1d_LoRA_SFT_32B" env BASE_MODEL=Qwen/Qwen2.5-VL-32B-Instruct MODE=lora RUN_TAG=32b \
      EPOCHS=1 BATCH=2 GRAD_ACC=8 bash scripts/02_train_sft_rocm192g.sh
    local sft_32b_merged="${PROJECT_ROOT}/outputs/sft_lora_32b_merged"
    if [[ -d "${sft_32b_merged}" ]]; then
      run_timed "Exp3g_LoRA_GRPO_32B" env SFT_CKPT="${sft_32b_merged}" TUNER=lora RUN_TAG=32b \
        BATCH=2 GRAD_ACC=8 EPOCHS=1 GRPO_TRAIN="${GTRAIN_PATH}" GRPO_VAL="${GVAL_PATH}" \
        bash scripts/04_train_grpo_rocm192g.sh
      push_and_clean "${PROJECT_ROOT}/outputs/grpo_full_4d_32b" "fanyib/Qwen2.5-VL-32B-DocGuard-LoRA-GRPO"
    fi
  fi
}

case "${TIER}" in
  1) tier1 ;;
  2) tier2 ;;
  3) tier3 ;;
  all) tier1; tier2; tier3 ;;
  *) echo "Unknown TIER=${TIER}. Use 1 | 2 | 3 | all"; exit 1 ;;
esac

log_time "[Queue Finished] TIER=${TIER}"
