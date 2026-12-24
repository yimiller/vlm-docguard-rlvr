#!/usr/bin/env bash
# ==============================================================================
# Squeeze-Every-Drop Evaluation & Serving Queue for ModelScope NVIDIA 24G (CUDA)
#
# 1) Evaluates every locally available checkpoint from Tier-1/2/3 training runs
# 2) Exports AWQ-INT4 quantized Full-GRPO model + renders Pareto plots & LaTeX tables
# 3) Sweeps vLLM streaming concurrency (1, 4, 8, 16, 32) for QPS / P50-P95 TTFT / TPOT
#
# Usage:
#   bash scripts/07_run_cuda24g_queue.sh
#   RUN_BF16_SWEEP=1 bash scripts/07_run_cuda24g_queue.sh   # optional BF16 baseline serving sweep
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

mkdir -p outputs
TIME_LOG="${PROJECT_ROOT}/outputs/cuda_queue_times.log"
touch "${TIME_LOG}"
log_time() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${TIME_LOG}"; }

latest_ckpt() {
  local out_dir="$1"
  ls -td "${out_dir}"/v*/checkpoint-* 2>/dev/null | head -n 1 || true
}
dir_or_empty() {
  [[ -d "$1" ]] && echo "$1" || true
}

export CKPT_LORA_SFT="$(dir_or_empty outputs/sft_lora_7b_merged || dir_or_empty outputs/sft_lora_merged)"
export CKPT_FULL_SFT="$(latest_ckpt outputs/sft_full)"
export CKPT_FULL_DPO="$(latest_ckpt outputs/dpo_full_hard || latest_ckpt outputs/dpo_full)"
export CKPT_DPO_RANDOM="$(latest_ckpt outputs/dpo_full_random)"
export CKPT_GRPO_NOGIOU="$(latest_ckpt outputs/grpo_no_giou)"
export CKPT_GRPO_NOLENGTH="$(latest_ckpt outputs/grpo_no_length)"
export CKPT_FULL_GRPO="$(latest_ckpt outputs/grpo_full_4d)"
export CKPT_GRPO_G16="$(latest_ckpt outputs/grpo_full_4d_g16)"
export CKPT_GRPO_SEED123="$(latest_ckpt outputs/grpo_full_4d_seed123)"
export CKPT_3B_GRPO="$(latest_ckpt outputs/grpo_full_4d_3b)"
export CKPT_32B_GRPO="$(latest_ckpt outputs/grpo_full_4d_32b)"

log_time "Discovered checkpoints:"
for var in CKPT_LORA_SFT CKPT_FULL_SFT CKPT_FULL_DPO CKPT_DPO_RANDOM CKPT_GRPO_NOGIOU \
           CKPT_GRPO_NOLENGTH CKPT_FULL_GRPO CKPT_GRPO_G16 CKPT_GRPO_SEED123 CKPT_3B_GRPO CKPT_32B_GRPO; do
  log_time "  ${var}=${!var:-<missing>}"
done

# --- 1+2: Evaluate all checkpoints, AWQ-INT4 export, Pareto plot ---
log_time "Running full evaluation + AWQ export + Pareto plotting..."
RUN_AWQ_EXPORT=1 bash scripts/05_eval_and_vllm_cuda24g.sh 2>&1 | tee -a "${TIME_LOG}"

# --- 3: vLLM serving concurrency sweep ---
wait_for_server() {
  local url="$1"
  for _ in $(seq 1 120); do
    if python -c "import urllib.request; urllib.request.urlopen('${url}', timeout=2).read()" >/dev/null 2>&1; then
      return 0
    fi
    sleep 3
  done
  return 1
}

serve_and_sweep() {
  local model_dir="$1"
  local served_name="$2"
  local tag="$3"
  local port="$4"
  shift 4
  local concs=("$@")

  if [[ ! -d "${model_dir}" ]]; then
    log_time "[Skip] ${tag}: model dir ${model_dir} missing."
    return 0
  fi

  log_time "[vLLM] Starting ${served_name} from ${model_dir} on port ${port}..."
  vllm serve "${model_dir}" \
    --served-model-name "${served_name}" \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.92 \
    --trust-remote-code \
    --port "${port}" > "outputs/vllm_serve_${tag}.log" 2>&1 &
  local server_pid=$!
  trap 'kill ${server_pid} 2>/dev/null || true' RETURN

  if ! wait_for_server "http://127.0.0.1:${port}/health"; then
    log_time "[Error] vLLM server ${served_name} failed to become healthy; see outputs/vllm_serve_${tag}.log"
    kill "${server_pid}" 2>/dev/null || true
    return 1
  fi

  for conc in "${concs[@]}"; do
    log_time "[Bench] ${tag} concurrency=${conc}"
    python -m docguard.eval.benchmark_vllm \
      --base-url "http://127.0.0.1:${port}/v1" \
      --model "${served_name}" \
      --dataset data/processed/test_eval.jsonl \
      --concurrency "${conc}" \
      --max-samples 200 \
      --save-preds "outputs/preds_vllm_${tag}_c${conc}.jsonl" \
      --report-json "outputs/vllm_bench_${tag}_c${conc}.json"

    head -n 200 data/processed/test_eval.jsonl > outputs/test_eval_200.jsonl
    python -m docguard.eval.evaluate_predictions \
      --model-name "vLLM-${tag} (C=${conc})" \
      --predictions "outputs/preds_vllm_${tag}_c${conc}.jsonl" \
      --ground-truth outputs/test_eval_200.jsonl \
      --summary-json outputs/vllm_eval_summary.json 2>/dev/null || true
  done

  kill "${server_pid}" 2>/dev/null || true
  wait "${server_pid}" 2>/dev/null || true
  trap - RETURN
}

if [[ -d outputs/grpo_full_awq_int4 ]]; then
  serve_and_sweep outputs/grpo_full_awq_int4 docguard-7b-awq awq 8000 1 4 8 16 32
else
  log_time "[Warn] outputs/grpo_full_awq_int4 not found; skipping AWQ vLLM concurrency sweep."
fi

if [[ "${RUN_BF16_SWEEP:-0}" == "1" ]]; then
  BF16_MODEL="$(latest_ckpt outputs/grpo_full_4d)"
  if [[ -n "${BF16_MODEL}" ]]; then
    serve_and_sweep "${BF16_MODEL}" docguard-7b-bf16 bf16 8001 1 4 8
  fi
fi

# Re-render Pareto plot in case AWQ or vLLM eval added entries
if [[ -f outputs/eval_summary.json ]]; then
  python -m docguard.eval.plot_pareto \
    --summary-json outputs/eval_summary.json \
    --out-figure assets/ablation_results.png \
    --out-table outputs/results_table.md
fi

log_time "[Done] NVIDIA 24G evaluation & serving queue finished."
