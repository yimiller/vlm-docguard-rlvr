"""Build SFT, DPO, GRPO (RLVR), and Evaluation JSONL Splits for ms-swift.

Example CLI usage (run on local machine or ModelScope FREE CPU instance):
    python -m docguard.data.build_datasets \
        --output-dir data/processed \
        --sft-train 3000 \
        --dpo-train 2000 \
        --grpo-train 1800 \
        --val-size 200 \
        --test-size 400 \
        --cord-real-samples 600
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List

from docguard.data.prompts import SYSTEM_PROMPT, build_user_prompt
from docguard.data.synthetic_bench import (
    DocSample,
    generate_procedural_samples,
    try_adapt_public_cord_receipts,
)


def to_sft_record(sample: DocSample) -> Dict[str, Any]:
    """ms-swift standard multimodal SFT JSONL schema."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt()},
            {"role": "assistant", "content": sample.to_gold_assistant_text()},
        ],
        "images": [sample.image_path],
    }


def to_dpo_record(sample: DocSample, rejected_override: str | None = None) -> Dict[str, Any]:
    """ms-swift standard multimodal DPO JSONL schema (`messages` chosen + `rejected_response`)."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt()},
            {"role": "assistant", "content": sample.to_gold_assistant_text()},
        ],
        "rejected_response": rejected_override if rejected_override is not None else sample.hard_negative_response,
        "images": [sample.image_path],
    }


def to_grpo_record(sample: DocSample) -> Dict[str, Any]:
    """ms-swift standard multimodal GRPO JSONL schema (`solution` passed as kwargs to ORMs)."""
    return {
        "id": sample.sample_id,
        "split_tag": sample.split_tag,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt()},
        ],
        "images": [sample.image_path],
        "solution": json.dumps(sample.to_solution_dict(), ensure_ascii=False),
    }


def _write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_all_splits(
    output_dir: Path,
    sft_train: int = 3000,
    dpo_train: int = 2000,
    grpo_train: int = 1800,
    val_size: int = 200,
    test_size: int = 400,
    cord_real_samples: int = 0,
    seed: int = 42,
    workers: int = 0,
) -> Dict[str, int]:
    """Generate images and export SFT, DPO, GRPO, and Test JSONL manifests."""
    img_root = output_dir / "images"
    if workers <= 0:
        workers = 1 if os.name == "nt" else min(8, os.cpu_count() or 1)

    # 1. Optional real CORD-v2 receipts with verifiable compliance overlays (fails fast offline)
    real_pool: List[DocSample] = []
    if cord_real_samples > 0:
        real_pool = try_adapt_public_cord_receipts(img_root / "cord_real", cord_real_samples, seed=seed)

    # 2. Procedural multi-scenario splits (strictly disjoint seeds so zero train/test leakage!)
    sft_samples = generate_procedural_samples(
        img_root / "sft", sft_train, seed=seed + 101, ood_ratio=0.05, prefix="sft", workers=workers
    )
    dpo_samples = generate_procedural_samples(
        img_root / "dpo", dpo_train, seed=seed + 202, ood_ratio=0.10, prefix="dpo", workers=workers
    )
    grpo_samples = generate_procedural_samples(
        img_root / "grpo", grpo_train, seed=seed + 303, ood_ratio=0.15, prefix="grpo", workers=workers
    )
    val_samples = generate_procedural_samples(
        img_root / "val", val_size, seed=seed + 404, ood_ratio=0.20, prefix="val", workers=workers
    )
    # Test set deliberately includes 40% OOD layouts (dark poster themes, shifted watermarks, blur/noise)
    test_samples = generate_procedural_samples(
        img_root / "test", test_size, seed=seed + 505, ood_ratio=0.40, prefix="test", workers=workers
    )

    if real_pool:
        n_test_real = min(len(real_pool) // 5, 100)
        test_samples.extend(real_pool[:n_test_real])
        rem = real_pool[n_test_real:]
        half = len(rem) // 2
        sft_samples.extend(rem[:half])
        grpo_samples.extend(rem[half:])

    # Random-negative DPO ablation: rotate `rejected_response` across unrelated samples so the
    # model sees off-topic/naive negatives instead of targeted spatial hard negatives.
    n_dpo = len(dpo_samples)
    if n_dpo > 1:
        offset = min(7, n_dpo - 1)
        random_neg_records = (
            to_dpo_record(
                dpo_samples[i],
                rejected_override=dpo_samples[(i + offset) % n_dpo].hard_negative_response,
            )
            for i in range(n_dpo)
        )
    else:
        random_neg_records = (to_dpo_record(s) for s in dpo_samples)

    stats = {
        "sft_train": _write_jsonl(output_dir / "sft_train.jsonl", (to_sft_record(s) for s in sft_samples)),
        "sft_val": _write_jsonl(output_dir / "sft_val.jsonl", (to_sft_record(s) for s in val_samples)),
        "dpo_train": _write_jsonl(output_dir / "dpo_train.jsonl", (to_dpo_record(s) for s in dpo_samples)),
        "dpo_random_train": _write_jsonl(output_dir / "dpo_train_random.jsonl", random_neg_records),
        "dpo_val": _write_jsonl(output_dir / "dpo_val.jsonl", (to_dpo_record(s) for s in val_samples[:100])),
        "grpo_train": _write_jsonl(output_dir / "grpo_train.jsonl", (to_grpo_record(s) for s in grpo_samples)),
        "grpo_val": _write_jsonl(output_dir / "grpo_val.jsonl", (to_grpo_record(s) for s in val_samples[:100])),
        "test_eval": _write_jsonl(output_dir / "test_eval.jsonl", (to_grpo_record(s) for s in test_samples)),
        "real_cord_loaded": len(real_pool),
    }

    with (output_dir / "dataset_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VLM-DocGuard SFT / DPO / GRPO / Test datasets.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sft-train", type=int, default=3000)
    parser.add_argument("--dpo-train", type=int, default=2000)
    parser.add_argument("--grpo-train", type=int, default=1800)
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=400)
    parser.add_argument("--cord-real-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0, help="Parallel image rendering workers (0=auto)")
    args = parser.parse_args()

    stats = build_all_splits(
        output_dir=args.output_dir,
        sft_train=args.sft_train,
        dpo_train=args.dpo_train,
        grpo_train=args.grpo_train,
        val_size=args.val_size,
        test_size=args.test_size,
        cord_real_samples=args.cord_real_samples,
        seed=args.seed,
        workers=args.workers,
    )
    print("[DocGuard] Dataset build complete:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
