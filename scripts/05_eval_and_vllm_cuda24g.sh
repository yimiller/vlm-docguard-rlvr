#!/usr/bin/env bash
# ==============================================================================
# Step 5: Run on ModelScope NVIDIA CUDA (24GB VRAM) Free Instance
# Evaluates Base / LoRA-SFT / Full-SFT / Full-DPO / Full-GRPO on test_eval.jsonl,
# exports AWQ-INT4 quantized deployment model, benchmarks vLLM QPS & TTFT,
# and renders publication-grade ablation figures & LaTeX tables.
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

TEST_JSONL="data/processed/test_eval.jsonl"
SUMMARY_JSON="outputs/eval_summary.json"
export USE_SWIFT_V5=0
export MAX_PIXELS="${MAX_PIXELS:-602112}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

run_eval_for_ckpt() {
  local label="$1"
  local ckpt="$2"
  local slug="$3"
  local pred_file="outputs/preds_${slug}.jsonl"

  if [[ ! -d "${ckpt}" && "${ckpt}" != Qwen/* ]]; then
    echo "[Skip] Checkpoint ${ckpt} not found locally for ${label}."
    return 0
  fi

  echo "============================================================"
  echo "[Infer] Evaluating ${label} (${ckpt})..."
  echo "============================================================"
  swift infer \
    --model "${ckpt}" \
    --val_dataset "${TEST_JSONL}" \
    --torch_dtype bfloat16 \
    --max_new_tokens 768 \
    --temperature 0.0 \
    --result_path "${pred_file}"

  python -m docguard.eval.evaluate_predictions \
    --model-name "${label}" \
    --predictions "${pred_file}" \
    --ground-truth "${TEST_JSONL}" \
    --summary-json "${SUMMARY_JSON}" \
    --autopsy-md "outputs/autopsy_${slug}.md"
}

# 1. Evaluate all checkpoints present
run_eval_for_ckpt "Qwen2.5-VL-7B (Base)" "Qwen/Qwen2.5-VL-7B-Instruct" "base"
[[ -n "${CKPT_LORA_SFT:-}" ]] && run_eval_for_ckpt "LoRA-SFT (7B)" "${CKPT_LORA_SFT}" "lora_sft"
[[ -n "${CKPT_FULL_SFT:-}" ]] && run_eval_for_ckpt "Full-SFT (7B)" "${CKPT_FULL_SFT}" "full_sft"
[[ -n "${CKPT_FULL_DPO:-}" ]] && run_eval_for_ckpt "Full-DPO HardNeg (7B)" "${CKPT_FULL_DPO}" "full_dpo"
[[ -n "${CKPT_DPO_RANDOM:-}" ]] && run_eval_for_ckpt "Full-DPO RandomNeg (7B)" "${CKPT_DPO_RANDOM}" "dpo_random"
[[ -n "${CKPT_GRPO_NOGIOU:-}" ]] && run_eval_for_ckpt "GRPO w/o GIoU (7B)" "${CKPT_GRPO_NOGIOU}" "grpo_nogiou"
[[ -n "${CKPT_GRPO_NOLENGTH:-}" ]] && run_eval_for_ckpt "GRPO w/o LengthReg (7B)" "${CKPT_GRPO_NOLENGTH}" "grpo_nolength"
[[ -n "${CKPT_FULL_GRPO:-}" ]] && run_eval_for_ckpt "Full-GRPO 4D-RLVR (7B)" "${CKPT_FULL_GRPO}" "full_grpo"
[[ -n "${CKPT_GRPO_G16:-}" ]] && run_eval_for_ckpt "Full-GRPO G=16 (7B)" "${CKPT_GRPO_G16}" "grpo_g16"
[[ -n "${CKPT_GRPO_SEED123:-}" ]] && run_eval_for_ckpt "Full-GRPO Seed123 (7B)" "${CKPT_GRPO_SEED123}" "grpo_seed123"
[[ -n "${CKPT_3B_GRPO:-}" ]] && run_eval_for_ckpt "Full-GRPO 4D-RLVR (3B)" "${CKPT_3B_GRPO}" "grpo_3b"
[[ -n "${CKPT_32B_GRPO:-}" ]] && run_eval_for_ckpt "LoRA-GRPO 4D-RLVR (32B)" "${CKPT_32B_GRPO}" "grpo_32b"

# 2. Optional AWQ-INT4 Quantization on 24G NVIDIA GPU for High-QPS Production Serving
if [[ -n "${CKPT_FULL_GRPO:-}" && "${RUN_AWQ_EXPORT:-0}" == "1" ]]; then
  echo "[Quantize] Exporting AWQ-INT4 checkpoint for 24G production serving..."
  swift export \
    --model "${CKPT_FULL_GRPO}" \
    --dataset data/processed/sft_val.jsonl \
    --quant_bits 4 \
    --quant_method awq \
    --output_dir outputs/grpo_full_awq_int4
  run_eval_for_ckpt "Full-GRPO (AWQ-INT4)" "outputs/grpo_full_awq_int4" "full_grpo_awq"
fi

# 3. Render final publication-grade figures & LaTeX/Markdown tables
python -m docguard.eval.plot_pareto \
  --summary-json "${SUMMARY_JSON}" \
  --out-figure assets/ablation_results.png \
  --out-table outputs/results_table.md

echo "[Done] All evaluation artifacts written to outputs/ and assets/ablation_results.png"
