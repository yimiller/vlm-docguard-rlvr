"""Four-dimensional Verifiable Rewards (RLVR) for Multimodal GRPO Training.

Reward Channels:
    1. `compute_format_reward`     (R_fmt  in [0, 1]): XML layout + JSON validity + strict schema compliance.
    2. `compute_field_f1_reward`   (R_fld  in [0, 1]): Risk classification accuracy + structured key-value extraction F1.
    3. `compute_bbox_giou_reward`  (R_iou  in [0, 1]): Generalized IoU (GIoU) + IoU spatial grounding reward.
       - Solves zero-gradient plateau when early rollouts do not overlap small watermark/tampered regions.
    4. `compute_length_reg_reward` (R_len  in [0, 1]): Reasoning budget window + n-gram anti-repetition penalty.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from docguard.schema import ParsedCompletion, parse_completion, parse_ground_truth, validate_and_normalize_bbox

_CURRENCY_CLEAN_RE = re.compile(r"[¥￥$€,\s元圆]")
_FLOAT_RE = re.compile(r"^[-+]?\d+(?:\.\d+)?$")


def _normalize_value_str(val: Any) -> str:
    """Normalize field value string for OCR-tolerant exact/numeric comparison."""
    if val is None:
        return ""
    if isinstance(val, bool):
        return "true" if val else "false"
    s = str(val).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def values_match(pred_val: Any, gt_val: Any, rel_tol: float = 1e-2, abs_tol: float = 0.05) -> bool:
    """Compare predicted and ground-truth field values with numeric & currency normalization."""
    p_str = _normalize_value_str(pred_val)
    g_str = _normalize_value_str(gt_val)
    if not p_str and not g_str:
        return True
    if p_str.lower() == g_str.lower():
        return True

    # Try numeric comparison after stripping currency symbols / thousands separators
    p_num_s = _CURRENCY_CLEAN_RE.sub("", p_str)
    g_num_s = _CURRENCY_CLEAN_RE.sub("", g_str)
    if _FLOAT_RE.match(p_num_s) and _FLOAT_RE.match(g_num_s):
        p_num = float(p_num_s)
        g_num = float(g_num_s)
        diff = abs(p_num - g_num)
        if diff <= max(abs_tol, rel_tol * max(abs(g_num), 1e-6)):
            return True
    return False


def compute_iou_and_giou(box_a: Sequence[float], box_b: Sequence[float]) -> Tuple[float, float]:
    """Compute exact IoU in [0, 1] and Generalized IoU (GIoU) in [-1, 1] for [x1, y1, x2, y2]."""
    ax1, ay1, ax2, ay2 = float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3])
    bx1, by1, bx2, by2 = float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3])

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0, -1.0

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union_area = area_a + area_b - inter_area
    if union_area <= 0.0:
        return 0.0, -1.0
    iou = inter_area / union_area

    # Smallest enclosing convex box C
    enc_x1 = min(ax1, bx1)
    enc_y1 = min(ay1, by1)
    enc_x2 = max(ax2, bx2)
    enc_y2 = max(ay2, by2)
    enc_area = max(0.0, enc_x2 - enc_x1) * max(0.0, enc_y2 - enc_y1)
    if enc_area <= 0.0:
        return iou, iou

    giou = iou - (enc_area - union_area) / enc_area
    return float(iou), float(max(-1.0, min(1.0, giou)))


def compute_format_reward(completion: str, parsed: Optional[ParsedCompletion] = None) -> float:
    """Graduated format & schema reward in [0.0, 1.0].

    Breakdown:
        +0.25: Contains `<think>...</think>` and `<answer>...</answer>` tags
        +0.25: Strict XML layout (ordered tags, non-empty think, no stray outside text)
        +0.25: `<answer>` parses as a valid JSON dictionary
        +0.25: Passes full schema & semantic type consistency checks
    """
    p = parsed if parsed is not None else parse_completion(completion)
    score = 0.0
    if p.think_text is not None and p.answer_raw is not None:
        score += 0.25
        if p.has_strict_xml and len(p.think_text) >= 10:
            score += 0.25
    if p.is_json_valid:
        score += 0.25
    if p.is_schema_valid:
        score += 0.25
    return round(score, 4)


def compute_field_f1_reward(
    completion: str,
    solution: Any,
    parsed: Optional[ParsedCompletion] = None,
) -> float:
    """Verifiable Compliance Decision + Structured Key-Value Extraction F1 reward in [0.0, 1.0].

    Weights:
        - 0.50 * Compliance & Risk Classification Score:
            +0.20 if `doc_type` matches
            +0.40 if `is_compliant` matches
            +0.40 if `risk_type` matches
        - 0.50 * Structured Key-Value F1 over `extracted_fields`:
            Precision / Recall / F1 across ground-truth & predicted key-value pairs.
    """
    p = parsed if parsed is not None else parse_completion(completion)
    if not p.is_json_valid or p.payload is None:
        return 0.0

    gt = parse_ground_truth(solution)
    pred = p.payload

    # 1. Compliance & risk classification score
    cls_score = 0.0
    if pred.get("doc_type") == gt.get("doc_type"):
        cls_score += 0.20
    if isinstance(pred.get("is_compliant"), bool) and pred.get("is_compliant") == gt.get("is_compliant"):
        cls_score += 0.40
    if pred.get("risk_type") == gt.get("risk_type"):
        cls_score += 0.40

    # 2. Structured key-value extraction F1
    gt_fields: Dict[str, Any] = gt.get("extracted_fields") or {}
    pred_fields_raw = pred.get("extracted_fields")
    if not isinstance(pred_fields_raw, dict):
        kv_f1 = 0.0
    elif len(gt_fields) == 0 and len(pred_fields_raw) == 0:
        kv_f1 = 1.0
    elif len(gt_fields) == 0 or len(pred_fields_raw) == 0:
        kv_f1 = 0.0
    else:
        matched = 0
        for k, gt_v in gt_fields.items():
            if k in pred_fields_raw and values_match(pred_fields_raw[k], gt_v):
                matched += 1
        precision = matched / len(pred_fields_raw)
        recall = matched / len(gt_fields)
        kv_f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    total = 0.50 * cls_score + 0.50 * kv_f1
    return round(float(total), 4)


def compute_bbox_giou_reward(
    completion: str,
    solution: Any,
    parsed: Optional[ParsedCompletion] = None,
) -> float:
    """Spatial Evidence Grounding reward in [0.0, 1.0] using Hybrid IoU + Smooth GIoU.

    Formula for positive target box `gt_bbox`:
        R_iou = 0.70 * IoU + 0.30 * ((GIoU + 1.0) / 2.0)
    Why:
        When `IoU == 0` (non-overlapping boxes on small watermarks or price stickers),
        `0.30 * (GIoU + 1) / 2` stays strictly positive and increases monotonically as
        the predicted box moves closer to `gt_bbox`, preventing zero-variance GRPO groups.
    For compliant documents (`gt_bbox == []`):
        Returns 1.0 iff predicted `evidence_bbox` is empty (`[]`/`None`), else 0.0 (penalizes false-positive grounding).
    """
    p = parsed if parsed is not None else parse_completion(completion)
    if not p.is_json_valid or p.payload is None:
        return 0.0

    gt = parse_ground_truth(solution)
    gt_ok, gt_bbox = validate_and_normalize_bbox(gt.get("evidence_bbox"))
    if not gt_ok or gt_bbox is None:
        return 0.0

    pred_ok, pred_bbox = validate_and_normalize_bbox(p.payload.get("evidence_bbox"))
    if not pred_ok or pred_bbox is None:
        return 0.0

    # Compliant document without visual violation region
    if len(gt_bbox) == 0:
        return 1.0 if len(pred_bbox) == 0 else 0.0

    # Non-compliant document requiring visual evidence localization
    if len(pred_bbox) == 0:
        return 0.0

    iou, giou = compute_iou_and_giou(pred_bbox, gt_bbox)
    smooth_giou = max(0.0, (giou + 1.0) / 2.0)
    reward = 0.70 * iou + 0.30 * smooth_giou
    return round(float(min(1.0, max(0.0, reward))), 4)


def _char_ngram_distinct_ratio(text: str, n: int = 8) -> float:
    """Measure character n-gram uniqueness in [0.0, 1.0] to catch degenerate repetition loops."""
    compact = re.sub(r"\s+", " ", text.strip())
    if len(compact) < n * 2:
        return 1.0
    ngrams = [compact[i : i + n] for i in range(len(compact) - n + 1)]
    if not ngrams:
        return 1.0
    return len(set(ngrams)) / len(ngrams)


def compute_length_reg_reward(
    completion: str,
    min_think_chars: int = 40,
    max_think_chars: int = 600,
    hard_limit_chars: int = 1200,
    parsed: Optional[ParsedCompletion] = None,
) -> float:
    """Anti-collapse & anti-repetition `<think>` budget regularizer in [0.0, 1.0].

    Prevents two classic GRPO failure modes:
        1. Reasoning Collapse (`<think></think>` empty shortcutting) -> penalized below `min_think_chars`.
        2. Verbosity / Repetition Hacking (repeating phrases to inflate rollout length) -> penalized above
           `max_think_chars` and multiplied by an n-gram distinctness penalty when repetition is detected.
    """
    p = parsed if parsed is not None else parse_completion(completion)
    if p.think_text is None:
        return 0.0

    n_chars = len(p.think_text.strip())
    if n_chars == 0:
        return 0.0

    if n_chars < min_think_chars:
        len_score = n_chars / float(min_think_chars)
    elif n_chars <= max_think_chars:
        len_score = 1.0
    elif n_chars >= hard_limit_chars:
        len_score = 0.0
    else:
        len_score = 1.0 - (n_chars - max_think_chars) / float(hard_limit_chars - max_think_chars)

    distinct_ratio = _char_ngram_distinct_ratio(p.think_text, n=8)
    # Normal prose has 8-gram distinctness > 0.80; repetition loops drop below 0.50
    rep_factor = 1.0 if distinct_ratio >= 0.75 else max(0.0, distinct_ratio / 0.75)

    return round(float(len_score * rep_factor), 4)


def compute_composite_reward(
    completion: str,
    solution: Any,
    weights: Tuple[float, float, float, float] = (0.20, 0.40, 0.30, 0.10),
) -> Dict[str, float]:
    """Compute all 4 sub-rewards and their weighted composite total."""
    parsed = parse_completion(completion)
    r_fmt = compute_format_reward(completion, parsed=parsed)
    r_fld = compute_field_f1_reward(completion, solution, parsed=parsed)
    r_iou = compute_bbox_giou_reward(completion, solution, parsed=parsed)
    r_len = compute_length_reg_reward(completion, parsed=parsed)

    w_fmt, w_fld, w_iou, w_len = weights
    total = w_fmt * r_fmt + w_fld * r_fld + w_iou * r_iou + w_len * r_len
    return {
        "format": r_fmt,
        "field_f1": r_fld,
        "bbox_giou": r_iou,
        "length_reg": r_len,
        "total": round(float(total), 4),
    }
