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
│   ├── 01_prepare_data_cpu.sh     # [CPU] Unit tests + dataset construction (CORD-v2 + procedural ID/OOD)
│   ├── 02_train_sft_rocm192g.sh   # [MI300X 192G ROCm] Exp 1a (LoRA-SFT) & Exp 1b (7B Full-SFT, SDPA)
│   ├── 03_train_dpo_rocm192g.sh   # [MI300X 192G ROCm] Exp 2 (7B Full-Parameter Offline DPO)
│   ├── 04_train_grpo_rocm192g.sh  # [MI300X 192G ROCm] Exp 3 (7B Full-GRPO 4D-RLVR + reward ablations)
│   ├── 05_eval_and_vllm_cuda24g.sh# [NVIDIA 24G CUDA] Test evaluation + AWQ-INT4 export + Pareto plotting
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
# 1. Smoke test (5 steps, < 3 minutes) to verify VRAM & SDPA kernels
SMOKE_TEST=1 MODE=full bash scripts/02_train_sft_rocm192g.sh

# 2. Exp 1a & 1b: LoRA-SFT vs. Full-Parameter SFT cold-start
MODE=lora bash scripts/02_train_sft_rocm192g.sh
MODE=full bash scripts/02_train_sft_rocm192g.sh

# 3. Exp 2: Full-Parameter Offline DPO on spatial/risk hard negatives
bash scripts/03_train_dpo_rocm192g.sh

# 4. Exp 3: Full-Parameter Online GRPO (4D-RLVR) + Reward Ablations
ABLATION=full_4d   bash scripts/04_train_grpo_rocm192g.sh
ABLATION=no_giou   bash scripts/04_train_grpo_rocm192g.sh
ABLATION=no_length bash scripts/04_train_grpo_rocm192g.sh
```

### 4.3 Evaluation, Bad-Case Autopsy & `vLLM` Latency Benchmark (NVIDIA CUDA 24G)

```bash
# Run deterministic evaluation across all checkpoints + generate assets/ablation_results.png & LaTeX table
CKPT_LORA_SFT=outputs/sft_lora_merged \
CKPT_FULL_SFT=outputs/sft_full/v0-latest \
CKPT_FULL_DPO=outputs/dpo_full/v0-latest \
CKPT_GRPO_NOGIOU=outputs/grpo_no_giou/v0-latest \
CKPT_FULL_GRPO=outputs/grpo_full_4d/v0-latest \
RUN_AWQ_EXPORT=1 \
bash scripts/05_eval_and_vllm_cuda24g.sh

# Measure concurrent streaming QPS, P50/P95 TTFT (ms), and TPOT (ms) against vllm serve
python -m docguard.eval.benchmark_vllm \
  --base-url http://127.0.0.1:8000/v1 \
  --model docguard-7b \
  --dataset data/processed/test_eval.jsonl \
  --concurrency 8
```

---

## 5. Experiment Matrix

> *Run `scripts/05_eval_and_vllm_cuda24g.sh` to auto-populate `outputs/results_table.md` and `assets/ablation_results.png` from real checkpoint evaluations.*

| Exp ID | Paradigm | Tuner | Reward / Alignment Signal | Target Hypothesis Verified |
| :--- | :--- | :--- | :--- | :--- |
| **Exp 0** | `Qwen2.5-VL-7B-Instruct` | Zero-Shot | — | Baseline schema compliance, OCR extraction & ungrounded bbox rate |
| **Exp 1a** | LoRA-SFT ($r=32$) | LoRA + Merger | Supervised `<think>` + JSON | Low-rank adaptation ceiling on fine-grained OCR & `[0,1000]` grounding |
| **Exp 1b** | Full-SFT | Full LLM + Merger | Supervised `<think>` + JSON | Capacity gain of full-parameter cross-modal alignment vs. LoRA |
| **Exp 2** | Full-DPO ($\beta=0.1$) | Full LLM + Merger | Offline Hard-Negative Pairs | Offline preference ceiling & OOD layout generalization gap |
| **Exp 3a** | GRPO w/o GIoU | Full LLM + Merger | Format + Field-F1 + Length | Impact of removing spatial grounding supervision on risk hallucination |
| **Exp 3b** | **Full-GRPO (4D-RLVR)** | Full LLM + Merger | **Format + Field-F1 + Smooth-GIoU + Length** | **Pareto-optimal risk F1, IoU@0.5 recall & lowest hallucination rate** |
| **Exp 4** | **Full-GRPO (AWQ-INT4)** | 4-bit Serving | `vLLM` CUDA 24G Deployment | Throughput (QPS) & TTFT latency gain vs. BF16 accuracy retention |

---

## 6. License

Released under the [MIT License](pyproject.toml).
