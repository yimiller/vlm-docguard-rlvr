#!/usr/bin/env bash
# ==============================================================================
# Step 1: Run on ModelScope FREE CPU Instance (8C 32G - Zero GPU Quota Cost!)
# Builds SFT (3k), DPO (2k), GRPO (1.8k), Val (200), and Test (400+real) splits.
# ==============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

echo "[1/3] Installing vlm-docguard-rlvr in editable mode..."
pip install -e . --quiet

echo "[2/3] Running full unit-test suite before dataset generation..."
python -m unittest discover -s tests -v

echo "[3/3] Generating multimodal compliance & structured OCR splits..."
python -m docguard.data.build_datasets \
  --output-dir data/processed \
  --sft-train "${SFT_TRAIN:-3000}" \
  --dpo-train "${DPO_TRAIN:-2000}" \
  --grpo-train "${GRPO_TRAIN:-1800}" \
  --val-size "${VAL_SIZE:-200}" \
  --test-size "${TEST_SIZE:-400}" \
  --cord-real-samples "${CORD_REAL:-0}" \
  --workers "${WORKERS:-0}" \
  --seed 42

echo "[Done] Dataset ready under ${PROJECT_ROOT}/data/processed"
ls -lh data/processed/*.jsonl
