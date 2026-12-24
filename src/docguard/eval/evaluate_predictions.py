"""CLI to evaluate `ms-swift infer` or `vLLM` prediction JSONL files and update `eval_summary.json`.

Supports `ms-swift infer` output JSONL (which stores model output in `response`) aligned against
`test_eval.jsonl` (which stores ground-truth in `solution` and `split_tag`).

Usage:
    python -m docguard.eval.evaluate_predictions \
        --model-name "Full-GRPO (4D RLVR)" \
        --predictions outputs/preds_full_grpo.jsonl \
        --ground-truth data/processed/test_eval.jsonl \
        --summary-json outputs/eval_summary.json \
        --autopsy-md outputs/autopsy_full_grpo.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from docguard.eval.metrics import aggregate_records, evaluate_single_sample, format_badcase_markdown


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _extract_pred_text(row: Dict[str, Any]) -> str:
    for key in ("response", "prediction", "output", "completion"):
        if key in row and isinstance(row[key], str):
            return row[key]
    # Fallback: last assistant message
    msgs = row.get("messages")
    if isinstance(msgs, list) and msgs and msgs[-1].get("role") == "assistant":
        return str(msgs[-1].get("content", ""))
    return ""


def evaluate_file(
    model_name: str,
    pred_path: Path,
    gt_path: Path,
    summary_json: Path,
    autopsy_md: Path | None = None,
    qps: float | None = None,
    ttft_ms: float | None = None,
) -> Dict[str, Any]:
    preds = _read_jsonl(pred_path)
    gts = _read_jsonl(gt_path)
    if len(preds) != len(gts):
        raise ValueError(f"Line count mismatch: predictions={len(preds)} vs ground_truth={len(gts)}")

    records = []
    for idx, (p_row, g_row) in enumerate(zip(preds, gts)):
        pred_text = _extract_pred_text(p_row)
        sol = g_row["solution"]
        split_tag = str(g_row.get("split_tag", "id"))
        sid = str(g_row.get("id", f"sample_{idx:05d}"))
        records.append(evaluate_single_sample(pred_text, sol, split_tag=split_tag, sample_id=sid))

    summary = aggregate_records(records)
    if qps is not None:
        summary["vllm_qps"] = round(qps, 2)
    if ttft_ms is not None:
        summary["vllm_ttft_ms"] = round(ttft_ms, 1)

    # Merge into cumulative summary_json for multi-model comparison & Pareto plotting
    all_summaries: Dict[str, Any] = {}
    if summary_json.exists():
        with summary_json.open("r", encoding="utf-8") as f:
            all_summaries = json.load(f)
    all_summaries[model_name] = summary
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)

    if autopsy_md is not None:
        autopsy_md.parent.mkdir(parents=True, exist_ok=True)
        autopsy_md.write_text(format_badcase_markdown(model_name, summary), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VLM predictions on DocGuard test split.")
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, default=Path("outputs/eval_summary.json"))
    parser.add_argument("--autopsy-md", type=Path, default=None)
    parser.add_argument("--qps", type=float, default=None)
    parser.add_argument("--ttft-ms", type=float, default=None)
    args = parser.parse_args()

    res = evaluate_file(
        model_name=args.model_name,
        pred_path=args.predictions,
        gt_path=args.ground_truth,
        summary_json=args.summary_json,
        autopsy_md=args.autopsy_md,
        qps=args.qps,
        ttft_ms=args.ttft_ms,
    )
    print(f"[DocGuard Eval] {args.model_name}:", json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
