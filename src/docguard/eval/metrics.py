"""Comprehensive Multimodal Compliance, Extraction, and Spatial Grounding Evaluator."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence

from docguard.rewards import compute_iou_and_giou, values_match
from docguard.schema import VALID_RISK_TYPES, parse_completion, parse_ground_truth, validate_and_normalize_bbox


def evaluate_single_sample(
    prediction_text: str,
    solution_raw: Any,
    split_tag: str = "id",
    sample_id: str = "",
) -> Dict[str, Any]:
    """Evaluate one VLM prediction against ground-truth `solution` and classify failure mode."""
    gt = parse_ground_truth(solution_raw)
    parsed = parse_completion(prediction_text)

    gt_compliant = bool(gt["is_compliant"])
    gt_risk = str(gt["risk_type"])
    _, gt_bbox = validate_and_normalize_bbox(gt.get("evidence_bbox"))
    gt_bbox = gt_bbox or []
    gt_fields: Dict[str, Any] = gt.get("extracted_fields") or {}

    record: Dict[str, Any] = {
        "sample_id": sample_id,
        "split_tag": split_tag,
        "strict_xml": parsed.has_strict_xml,
        "schema_valid": parsed.is_schema_valid,
        "compliance_correct": False,
        "risk_gt": gt_risk,
        "risk_pred": "INVALID",
        "field_f1": 0.0,
        "bbox_iou": 0.0,
        "grounding_hit_50": False,
        "has_gt_box": len(gt_bbox) == 4,
        "ungrounded_hallucination": False,
        "think_chars": len(parsed.think_text) if parsed.think_text else 0,
        "error_category": "ok",
    }

    if not parsed.is_json_valid or parsed.payload is None:
        record["error_category"] = "json_or_xml_parse_failure"
        record["ungrounded_hallucination"] = True
        return record

    pred = parsed.payload
    pred_compliant = pred.get("is_compliant")
    pred_risk = str(pred.get("risk_type", "INVALID"))
    record["risk_pred"] = pred_risk

    if isinstance(pred_compliant, bool) and pred_compliant == gt_compliant:
        record["compliance_correct"] = True

    # Structured Field F1
    pred_fields = pred.get("extracted_fields")
    if isinstance(pred_fields, dict) and len(gt_fields) > 0 and len(pred_fields) > 0:
        matched = sum(1 for k, gv in gt_fields.items() if k in pred_fields and values_match(pred_fields[k], gv))
        prec = matched / len(pred_fields)
        rec = matched / len(gt_fields)
        record["field_f1"] = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    elif isinstance(pred_fields, dict) and len(gt_fields) == 0 and len(pred_fields) == 0:
        record["field_f1"] = 1.0

    # Spatial Grounding IoU & Hallucination Audit
    pred_box_ok, pred_bbox = validate_and_normalize_bbox(pred.get("evidence_bbox"))
    pred_bbox = pred_bbox if (pred_box_ok and pred_bbox is not None) else []

    if len(gt_bbox) == 0:
        # Compliant document: predicting any non-empty box is a false-positive visual hallucination
        if len(pred_bbox) == 0:
            record["bbox_iou"] = 1.0
            record["grounding_hit_50"] = True
        else:
            record["bbox_iou"] = 0.0
            record["ungrounded_hallucination"] = True
    else:
        if len(pred_bbox) == 4:
            iou, _ = compute_iou_and_giou(pred_bbox, gt_bbox)
            record["bbox_iou"] = iou
            record["grounding_hit_50"] = iou >= 0.50
            if pred_compliant is False and iou < 0.30:
                # Claimed non-compliant risk, but pointed to wrong visual region!
                record["ungrounded_hallucination"] = True
        else:
            record["bbox_iou"] = 0.0
            if pred_compliant is False:
                record["ungrounded_hallucination"] = True

    # Bad-Case Root-Cause Taxonomy
    if not parsed.is_schema_valid:
        record["error_category"] = "schema_violation"
    elif gt_compliant and pred_compliant is False:
        record["error_category"] = "false_positive_risk_overkill"
    elif (not gt_compliant) and pred_compliant is True:
        record["error_category"] = "missed_risk_false_negative"
    elif pred_risk != gt_risk:
        record["error_category"] = "wrong_fine_grained_risk_type"
    elif len(gt_bbox) == 4 and not record["grounding_hit_50"]:
        record["error_category"] = "ungrounded_spatial_localization_error"
    elif record["field_f1"] < 0.999:
        record["error_category"] = "ocr_field_extraction_mismatch"

    return record


def _compute_macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    f1s: List[float] = []
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        if tp + fn == 0 and tp + fp == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s) if f1s else 0.0


def aggregate_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-sample records into overall, ID/OOD breakdown, and Bad-Case taxonomy."""
    n = len(records)
    if n == 0:
        return {"num_samples": 0}

    pos_box_records = [r for r in records if r["has_gt_box"]]
    risk_labels = sorted(VALID_RISK_TYPES)
    macro_f1 = _compute_macro_f1(
        [r["risk_gt"] for r in records],
        [r["risk_pred"] for r in records],
        risk_labels,
    )

    error_counts = Counter(r["error_category"] for r in records if r["error_category"] != "ok")

    summary: Dict[str, Any] = {
        "num_samples": n,
        "schema_valid_rate": round(100.0 * sum(r["schema_valid"] for r in records) / n, 2),
        "strict_xml_rate": round(100.0 * sum(r["strict_xml"] for r in records) / n, 2),
        "compliance_acc": round(100.0 * sum(r["compliance_correct"] for r in records) / n, 2),
        "risk_macro_f1": round(100.0 * macro_f1, 2),
        "field_extraction_f1": round(100.0 * sum(r["field_f1"] for r in records) / n, 2),
        "positive_box_mean_iou": round(
            100.0 * (sum(r["bbox_iou"] for r in pos_box_records) / len(pos_box_records))
            if pos_box_records
            else 0.0,
            2,
        ),
        "grounding_recall_at_50": round(
            100.0 * (sum(r["grounding_hit_50"] for r in pos_box_records) / len(pos_box_records))
            if pos_box_records
            else 0.0,
            2,
        ),
        "ungrounded_hallucination_rate": round(
            100.0 * sum(r["ungrounded_hallucination"] for r in records) / n, 2
        ),
        "avg_think_chars": round(sum(r["think_chars"] for r in records) / n, 1),
        "bad_case_taxonomy": dict(error_counts.most_common()),
    }

    # Split breakdown (e.g., ID vs OOD vs Real-CORD)
    by_split: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_split[str(r.get("split_tag", "id"))].append(r)

    if len(by_split) > 1:
        summary["by_split"] = {
            sp: {
                "n": len(sub),
                "risk_macro_f1": round(
                    100.0
                    * _compute_macro_f1(
                        [x["risk_gt"] for x in sub], [x["risk_pred"] for x in sub], risk_labels
                    ),
                    2,
                ),
                "field_extraction_f1": round(100.0 * sum(x["field_f1"] for x in sub) / len(sub), 2),
                "grounding_recall_at_50": round(
                    100.0
                    * (
                        sum(x["grounding_hit_50"] for x in sub if x["has_gt_box"])
                        / max(1, sum(1 for x in sub if x["has_gt_box"]))
                    ),
                    2,
                ),
            }
            for sp, sub in sorted(by_split.items())
        }
    return summary


def format_badcase_markdown(model_name: str, summary: Dict[str, Any]) -> str:
    """Render an industrial Bad-Case Autopsy Markdown report."""
    lines = [
        f"## Bad-Case Autopsy Report: `{model_name}`",
        "",
        f"- **Total Samples**: {summary.get('num_samples', 0)}",
        f"- **Schema Valid Rate**: {summary.get('schema_valid_rate', 0):.2f}%",
        f"- **Risk Macro-F1**: {summary.get('risk_macro_f1', 0):.2f}%",
        f"- **Structured Field F1**: {summary.get('field_extraction_f1', 0):.2f}%",
        f"- **Grounding Recall@IoU>=0.5**: {summary.get('grounding_recall_at_50', 0):.2f}%",
        f"- **Ungrounded Hallucination Rate**: {summary.get('ungrounded_hallucination_rate', 0):.2f}% (lower is better)",
        "",
        "### Root-Cause Failure Breakdown",
        "| Error Category | Count | Share of Total (%) | Recommended Post-Training Fix |",
        "| :--- | ---: | ---: | :--- |",
    ]
    remedies = {
        "json_or_xml_parse_failure": "Increase `docguard_format` weight or check `max_completion_length` truncation.",
        "schema_violation": "Enforce boolean/enum type checks in SFT cold-start & format ORM.",
        "false_positive_risk_overkill": "Balance compliant negative samples & penalize non-empty bbox on clean docs.",
        "missed_risk_false_negative": "Add subtle corner watermark & micro-tampering hard positives to GRPO pool.",
        "wrong_fine_grained_risk_type": "Refine visual ambiguity boundary between watermark overlay vs prohibited claim.",
        "ungrounded_spatial_localization_error": "Enable `docguard_bbox_iou` Smooth-GIoU shaping (`w_iou=0.30`).",
        "ocr_field_extraction_mismatch": "Raise `MAX_PIXELS` resolution budget and unfreeze vision-language merger.",
    }
    n = max(1, int(summary.get("num_samples", 1)))
    taxonomy: Dict[str, int] = summary.get("bad_case_taxonomy") or {}
    if not taxonomy:
        lines.append("| *(Zero errors)* | 0 | 0.00% | — |")
    else:
        for cat, cnt in taxonomy.items():
            pct = 100.0 * cnt / n
            lines.append(f"| `{cat}` | {cnt} | {pct:.2f}% | {remedies.get(cat, 'Inspect raw rollouts')} |")
    return "\n".join(lines) + "\n"
