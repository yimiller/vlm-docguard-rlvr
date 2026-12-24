# VLM-DocGuard-RLVR: Grounded Visual Document Compliance & Structured Reasoning via Multimodal Post-Training

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](pyproject.toml)
[![Framework: ms-swift](https://img.shields.io/badge/Post--Training-ms--swift%20%7C%20GRPO-orange.svg)](src/docguard/swift_plugin.py)
[![Serving: vLLM](https://img.shields.io/badge/Serving-vLLM%20%7C%20AWQ--INT4-green.svg)](src/docguard/eval/benchmark_vllm.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](pyproject.toml)

> **Industrial Multimodal Post-Training Benchmark & Alignment Suite (`Qwen2.5-VL-7B-Instruct`)**  
> Systematic empirical study comparing **LoRA-SFT**, **Full-Parameter SFT**, **Offline Full-DPO**, and **Online Full-GRPO with 4D Verifiable Rewards (RLVR)** across visual risk auditing, document anti-tampering, and structured OCR extraction—trained on **192GB HBM3 (ROCm 7.2 SDPA)** and benchmarked on **NVIDIA CUDA (`vLLM` BF16 / AWQ-INT4)**.

<p align="center">
  <img src="assets/benchmark_samples_preview.png" width="96%" alt="VLM-DocGuard Multimodal Tasks Preview"/>
</p>

---

## 1. Motivation & Core Problem

In high-stakes industrial multimodal pipelines—such as **merchant ad compliance auditing** (illicit external traffic watermarks, prohibited superlative claims), **financial receipt reimbursement** (paste-over price tampering), and **clinical lab sheet interpretation** (critical abnormal indicators)—off-the-shelf Vision-Language Models (VLMs) and naive SFT fine-tunes exhibit two severe failure modes:

1. **Ungrounded Risk Hallucination**: Models frequently guess a risk label (`is_compliant = false`) without localizing the true visual anomaly region, causing unacceptable false-rejection rates or unexplainable machine-audit decisions.
2. **Sparse Spatial Gradient Plateau in Naive RL**: When applying standard Group Relative Policy Optimization (GRPO) with binary IoU thresholds or plain IoU on small corner watermarks / price stickers, early policy rollouts often have zero bounding-box overlap ($\text{IoU} = 0$) across all $G$ group samples, resulting in **zero within-group reward variance ($\sigma_R = 0$) and vanishing policy gradients**.

**VLM-DocGuard-RLVR** resolves both bottlenecks by coupling **structured `<think>` spatial chain-of-thought cold-start** with a **Four-Dimensional Verifiable Reward (4D-RLVR)** featuring dense **Smooth-GIoU spatial shaping** and **n-gram anti-repetition length regularization**.

---

## 2. Architecture & 4D-RLVR Formulation

```mermaid
flowchart LR
    A[Document Image<br/>Ad / Receipt / Lab Sheet] --> B[Cold-Start Full-SFT<br/>Qwen2.5-VL-7B]
    B --> C[Online Group Rollout<br/>G = 8 Completions]
    C --> D1[R_fmt: Strict XML<br/>& JSON Schema]
    C --> D2[R_fld: Risk Decision<br/>+ OCR Field F1]
    C --> D3[R_iou: Hybrid IoU +<br/>Smooth GIoU Shaping]
    C --> D4[R_len: Budget Window<br/>+ 8-gram Anti-Loop]
    D1 & D2 & D3 & D4 --> E[Group Advantage<br/>Normalization & KL Update]
    E --> F[CUDA vLLM Serving<br/>BF16 vs. AWQ-INT4]
```

### 2.1 Structured Grounded Output Contract

Every policy rollout is required to perform explicit spatial verification inside `<think>...</think>` using `Qwen2.5-VL` native `[0, 1000]` normalized coordinates before emitting strict JSON inside `<answer>...</answer>`:

```xml
<think>
1. Document Category: Layout structure matches `retail_receipt`.
2. Field Extraction: Verified store_name='Fresh Mart Co.', receipt_id='RC-882104', total_amount='328.50'.
3. Spatial Compliance Check: Detected `price_tampering` localized strictly at normalized box [650, 420, 910, 480]. Marking document as non-compliant.
</think>
<answer>
{
  "doc_type": "retail_receipt",
  "is_compliant": false,
  "risk_type": "price_tampering",
  "evidence_bbox": [650, 420, 910, 480],
  "extracted_fields": {
    "store_name": "Fresh Mart Co.",
    "receipt_id": "RC-882104",
    "total_amount": "328.50"
  }
}
</answer>
```

### 2.2 Four-Dimensional Verifiable Reward Design

For each prompt-image pair $x$ and sampled group outputs $\{y_1, \dots, y_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$, the scalar verifiable reward $R(x, y_i) \in [0, 1]$ is decomposed into four orthogonal channels (implemented in [`src/docguard/rewards.py`](src/docguard/rewards.py) and registered as plug-and-play `ms-swift` ORMs in [`src/docguard/swift_plugin.py`](src/docguard/swift_plugin.py)):

$$R(x, y_i) = w_{\text{fmt}} R_{\text{fmt}}(y_i) + w_{\text{fld}} R_{\text{fld}}(y_i, y^*) + w_{\text{iou}} R_{\text{iou}}(y_i, b^*) + w_{\text{len}} R_{\text{len}}(y_i)$$

with default weights $(w_{\text{fmt}}, w_{\text{fld}}, w_{\text{iou}}, w_{\text{len}}) = (0.20, 0.40, 0.30, 0.10)$:

1. **Graduated Format & Semantic Schema Reward ($R_{\text{fmt}} \in [0, 1]$)**: Awards incremental credit for valid `<think>`/`<answer>` tags (`+0.25`), strict tag ordering without stray text (`+0.25`), valid JSON parsing (`+0.25`), and cross-field semantic consistency (`is_compliant == true` $\iff$ `risk_type == "none"` and `evidence_bbox == []`, `+0.25`).
2. **Risk Decision & OCR Field-F1 Reward ($R_{\text{fld}} \in [0, 1]$)**: Combines document/compliance/risk classification accuracy ($50\%$) with currency- and tolerance-normalized key-value extraction F1 ($50\%$).
3. **Dense Hybrid IoU + Smooth-GIoU Spatial Grounding Reward ($R_{\text{iou}} \in [0, 1]$)**:
   - For non-compliant samples ($b^* \neq \emptyset$), let $C$ denote the smallest enclosing convex box of predicted box $\hat{b}$ and ground-truth box $b^*$, and $\text{GIoU}(\hat{b}, b^*) = \text{IoU}(\hat{b}, b^*) - \frac{|C \setminus (\hat{b} \cup b^*)|}{|C|} \in [-1, 1]$:
     $$R_{\text{iou}}(\hat{b}, b^*) = 0.70 \cdot \text{IoU}(\hat{b}, b^*) + 0.30 \cdot \max\!\left(0,\; \frac{\text{GIoU}(\hat{b}, b^*) + 1}{2}\right)$$
     Even when $\text{IoU}(\hat{b}, b^*) = 0$, the Smooth-GIoU term remains strictly positive and increases monotonically as $\hat{b}$ approaches $b^*$, preserving non-zero intra-group advantage variance $\hat{A}_i = \frac{R_i - \mu_R}{\sigma_R + \epsilon}$.
   - For compliant samples ($b^* = \emptyset$), $R_{\text{iou}} = \mathbb{I}[\hat{b} = \emptyset]$, directly penalizing hallucinated false-positive boxes.
4. **Anti-Collapse & Anti-Repetition Length Regularizer ($R_{\text{len}} \in [0, 1]$)**: Penalizes both empty `<think></think>` shortcutting ($< 40$ chars) and verbosity/repetition hacking ($> 600$ chars or 8-gram uniqueness ratio $< 0.75$).

---

## 3. Repository Structure

```text
vlm-docguard-rlvr/
├── src/docguard/
│   ├── schema.py                  # <think>/<answer> XML parser, JSON validator, [0,1000] bbox utils
│   ├── rewards.py                 # 4D verifiable rewards (Format, Field-F1, Smooth-GIoU, Length/Repetition)
│   ├── swift_plugin.py            # Plug-and-play ms-swift external_plugins ORM registry (v3/v4 compatible)
│   ├── data/
│   │   ├── prompts.py             # Canonical grounded auditing system & user prompts
│   │   ├── synthetic_bench.py     # Real CORD-v2 receipt adapter + multi-layout ID/OOD document renderer
│   │   └── build_datasets.py      # Generates disjoint SFT, DPO (hard negatives), GRPO, and Test splits
│   └── eval/
│       ├── metrics.py             # Macro-F1, Field-F1, Grounding R@0.5, Hallucination Rate & Bad-Case taxonomy
│       ├── evaluate_predictions.py# Multi-checkpoint evaluator & automated Bad-Case Autopsy Markdown generator
│       ├── benchmark_vllm.py      # Async streaming vLLM QPS, P50/P95 TTFT & TPOT latency benchmark
│       └── plot_pareto.py         # Publication-grade 2-panel ablation/Pareto plots & LaTeX booktabs exporter
├── scripts/
│   ├── 00_env_check.sh            # [Any] GPU / PyTorch / /mnt/workspace preflight self-check
│   ├── 01_prepare_data_cpu.sh     # [CPU] Unit tests + dataset construction (CORD-v2 + procedural ID/OOD)
│   ├── 02_train_sft_rocm192g.sh   # [MI300X 192G ROCm] LoRA/Full-SFT (multi-size/tag/seed capable, SDPA)
│   ├── 03_train_dpo_rocm192g.sh   # [MI300X 192G ROCm] Full/LoRA Offline DPO (hard vs. random negatives)
│   ├── 04_train_grpo_rocm192g.sh  # [MI300X 192G ROCm] GRPO 4D-RLVR + reward ablations + G/seed sweeps
│   ├── 05_eval_and_vllm_cuda24g.sh# [NVIDIA 24G CUDA] All-checkpoint eval + AWQ-INT4 + Pareto plots
│   ├── 06_run_rocm_gpu_queue.sh   # [MI300X 192G] Tiered experiment queue (skip-done + auto-backup/cleanup)
│   ├── 07_run_cuda24g_queue.sh    # [NVIDIA 24G] Auto-discover eval + vLLM concurrency sweep (1~32)
│   └── push_to_modelscope.py      # Intranet checkpoint uploader to ModelScope Hub with disk cleanup
├── docs/
│   ├── MODEL_SCOPE_RUNBOOK.md     # Step-by-step heterogeneous training & CUDA serving runbook
│   └── INTERVIEW_PLAYBOOK.md      # Technical deep-dive Q&A and PyTorch GRPO/DPO loss reference
└── tests/                         # 10 unit & end-to-end integration tests (zero GPU required)
```

---

## 4. Quickstart & Reproducibility

### 4.1 Local Verification & Dataset Build (CPU Only)

```bash
pip install -e .
python -m unittest discover -s tests -v

# Build full SFT (3k) / DPO (2k) / GRPO (1.8k) / Val (200) / Test (400 + real CORD-v2) splits
bash scripts/01_prepare_data_cpu.sh
```

### 4.2 Full-Parameter Post-Training (`Qwen2.5-VL-7B-Instruct` on 192GB HBM3 / Multi-GPU)

```bash
# 0. Smoke test (5 steps, < 3 minutes) to verify VRAM & SDPA kernels
SMOKE_TEST=1 MODE=full bash scripts/02_train_sft_rocm192g.sh
SMOKE_TEST=1 ABLATION=full_4d bash scripts/04_train_grpo_rocm192g.sh

# 1. Recommended: tiered queue saturating ModelScope 192G quota (skip-done + auto-backup)
TIER=1 bash scripts/06_run_rocm_gpu_queue.sh   # core 6 runs (~22h)
TIER=2 bash scripts/06_run_rocm_gpu_queue.sh   # DPO random-neg + G=16 + seed repeat (~21h)
TIER=3 bash scripts/06_run_rocm_gpu_queue.sh   # 3B routing tier (~4h); ENABLE_32B=1 adds 32B LoRA (~20h)

# 2. Or run single stages manually with custom tags/seeds
MODE=lora RUN_TAG=7b bash scripts/02_train_sft_rocm192g.sh
MODE=full bash scripts/02_train_sft_rocm192g.sh
SFT_CKPT="$(ls -td outputs/sft_full/v*/checkpoint-* | head -n 1)" RUN_TAG=hard bash scripts/03_train_dpo_rocm192g.sh
SFT_CKPT="$(ls -td outputs/sft_full/v*/checkpoint-* | head -n 1)" ABLATION=full_4d bash scripts/04_train_grpo_rocm192g.sh
```

### 4.3 Evaluation, Bad-Case Autopsy & `vLLM` Latency Benchmark (NVIDIA CUDA 24G)

```bash
# Recommended: auto-discover all checkpoints -> eval -> AWQ-INT4 -> vLLM concurrency 1/4/8/16/32 sweep
bash scripts/07_run_cuda24g_queue.sh

# Optional: also benchmark BF16 serving baseline
RUN_BF16_SWEEP=1 bash scripts/07_run_cuda24g_queue.sh

# Or evaluate a single checkpoint manually
python -m docguard.eval.benchmark_vllm \
  --base-url http://127.0.0.1:8000/v1 \
  --model docguard-7b-awq \
  --dataset data/processed/test_eval.jsonl \
  --concurrency 8
```

---

## 5. Experiment Matrix (Tiered Queue to Saturate 96h ROCm + 26h CUDA Quota)

> Run `TIER=1 bash scripts/06_run_rocm_gpu_queue.sh` -> `TIER=2` -> `TIER=3` on the 192G AMD instance, then `bash scripts/07_run_cuda24g_queue.sh` on the NVIDIA 24G instance. Each queue skips finished runs (`.done` marker), logs wall time, and optionally pushes checkpoints to ModelScope Hub before freeing disk.

| Tier | Exp ID | Paradigm / Model | Key Variable | Est. ROCm Time | Target Hypothesis Verified |
| :---: | :--- | :--- | :--- | :---: | :--- |
| 0 | **Exp 0** | `Qwen2.5-VL-7B-Instruct` | Zero-Shot Baseline | — | Baseline schema compliance, OCR extraction & ungrounded bbox rate |
| 1 | **Exp 1a** | LoRA-SFT (7B, r=32) | Parameter-Efficient | ~1.5h | Low-rank ceiling on fine-grained OCR & [0,1000] grounding |
| 1 | **Exp 1b** | Full-SFT (7B) | Full LLM + Merger | ~3h | Capacity gain of full-parameter cross-modal alignment vs. LoRA |
| 1 | **Exp 2a** | Full-DPO (7B, hard-neg) | beta=0.1, targeted failures | ~2.5h | Offline preference ceiling against spatial-shift & false-positive negatives |
| 1 | **Exp 3a** | GRPO w/o Smooth-GIoU (7B) | Ablate R_iou | ~6h | Removing spatial grounding reward increases ungrounded hallucination |
| 1 | **Exp 3b** | GRPO w/o Length-Reg (7B) | Ablate R_len | ~6h | Removing length/repetition reg leads to thinking collapse or loop inflation |
| 1 | **Exp 3c** | **Full-GRPO 4D-RLVR (7B)** | G=8, all 4 rewards | ~6.5h | Pareto-optimal risk F1, IoU@0.5 recall & lowest hallucination rate |
| 2 | **Exp 2b** | Full-DPO random-neg (7B) | Random negatives | ~2.5h | Proves structured hard-negative construction beats naive random pairs |
| 2 | **Exp 3d** | Full-GRPO 4D-RLVR (7B) | G=16 rollout scaling | ~12h | Group-size scaling effect on intra-group variance & convergence |
| 2 | **Exp 3e** | Full-GRPO 4D-RLVR (7B) | seed=123 repeat | ~6.5h | Multi-seed stability / error-bar rigor |
| 3 | **Exp 1c/3f** | Full-SFT + Full-GRPO (3B) | Small model tier | ~4h | High-throughput 3B triage vs. 7B escalation routing Pareto |
| 3 | **Exp 1d/3g** | LoRA-SFT + LoRA-GRPO (32B, opt.) | Capacity ceiling | ~20h | Scaling curve 3B -> 7B -> 32B under equivalent reward design |
| 3 | **Exp 4** | Full-GRPO AWQ-INT4 + `vLLM` | Serving C=1/4/8/16/32 | CUDA ~3h | Throughput (QPS), P50/P95 TTFT & TPOT vs. BF16 accuracy retention |

---

## 6. License

Released under the [MIT License](pyproject.toml).
