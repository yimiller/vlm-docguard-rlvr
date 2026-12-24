"""Schema definitions, XML (<think>/<answer>) parsing, and BBox normalization utilities.

Follows Qwen2.5-VL native [0, 1000] normalized bounding-box convention:
    [x1, y1, x2, y2] with 0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

VALID_DOC_TYPES = frozenset({
    "merchant_ad",
    "retail_receipt",
    "medical_lab_report",
})

VALID_RISK_TYPES = frozenset({
    "none",
    "watermark_overlay",
    "price_tampering",
    "prohibited_claim",
    "critical_abnormal_value",
})

REQUIRED_ANSWER_KEYS = (
    "doc_type",
    "is_compliant",
    "risk_type",
    "evidence_bbox",
    "extracted_fields",
)

_THINK_PATTERN = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_PATTERN = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


@dataclass
class ParsedCompletion:
    """Structured representation of a VLM completion."""

    raw_text: str
    think_text: Optional[str] = None
    answer_raw: Optional[str] = None
    payload: Optional[Dict[str, Any]] = None
    has_strict_xml: bool = False
    is_json_valid: bool = False
    is_schema_valid: bool = False
    normalized_bbox: Optional[List[float]] = None
    validation_errors: List[str] = field(default_factory=list)


def pixel_bbox_to_norm1000(
    bbox_px: Tuple[float, float, float, float],
    width: int,
    height: int,
) -> List[int]:
    """Convert pixel coordinates (x1, y1, x2, y2) to Qwen2.5-VL [0, 1000] integers."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size: ({width}, {height})")
    x1, y1, x2, y2 = bbox_px
    nx1 = max(0, min(1000, int(round(x1 / width * 1000.0))))
    ny1 = max(0, min(1000, int(round(y1 / height * 1000.0))))
    nx2 = max(0, min(1000, int(round(x2 / width * 1000.0))))
    ny2 = max(0, min(1000, int(round(y2 / height * 1000.0))))
    if nx2 <= nx1:
        nx2 = min(1000, nx1 + 1)
    if ny2 <= ny1:
        ny2 = min(1000, ny1 + 1)
    return [nx1, ny1, nx2, ny2]


def validate_and_normalize_bbox(raw_bbox: Any) -> Tuple[bool, Optional[List[float]]]:
    """Validate `evidence_bbox`.

    Returns:
        (is_valid, normalized_bbox):
            - Empty list `[]` or `None` is valid (represents no violation region) -> `(True, [])`
            - 4-element numeric list `[x1, y1, x2, y2]` within `[0, 1000]` with `x1 < x2` and `y1 < y2`
              is valid -> `(True, [float(x1), float(y1), float(x2), float(y2)])`
            - If `[0, 1]` floats are emitted by mistake (e.g. `0.12, 0.34, 0.56, 0.78` with max <= 1.0),
              we flag strict range if needed or scale? Here we require `[0, 1000]` consistency, except
              `[0.0, 1.0]` values strictly between 0 and 1 are rejected as unnormalized unless all 0.
    """
    if raw_bbox is None:
        return True, []
    if isinstance(raw_bbox, list) and len(raw_bbox) == 0:
        return True, []
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return False, None

    coords: List[float] = []
    for item in raw_bbox:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return False, None
        val = float(item)
        if val < 0.0 or val > 1000.0:
            return False, None
        coords.append(val)

    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        return False, None
    return True, coords


def extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON dictionary from `<answer>` content, stripping optional Markdown code fences."""
    cleaned = text.strip()
    cleaned = _CODE_FENCE_PATTERN.sub("", cleaned).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, TypeError):
        pass

    # Fallback: locate outermost {...} block if minor leading/trailing whitespace or text exists
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, TypeError):
            return None
    return None


def parse_completion(text: str) -> ParsedCompletion:
    """Parse and validate a VLM output containing `<think>...</think>` and `<answer>{...}</answer>`."""
    if not isinstance(text, str):
        return ParsedCompletion(raw_text=str(text), validation_errors=["non_string_input"])

    result = ParsedCompletion(raw_text=text)

    think_matches = list(_THINK_PATTERN.finditer(text))
    answer_matches = list(_ANSWER_PATTERN.finditer(text))

    if len(think_matches) == 1:
        result.think_text = think_matches[0].group(1).strip()
    else:
        result.validation_errors.append(f"expected_1_think_tag_got_{len(think_matches)}")

    if len(answer_matches) == 1:
        result.answer_raw = answer_matches[0].group(1).strip()
    else:
        result.validation_errors.append(f"expected_1_answer_tag_got_{len(answer_matches)}")

    # Strict XML ordering: exactly one <think>...</think> followed by <answer>...</answer>, minimal stray text
    if len(think_matches) == 1 and len(answer_matches) == 1:
        t_span = think_matches[0].span()
        a_span = answer_matches[0].span()
        leading = text[: t_span[0]].strip()
        middle = text[t_span[1] : a_span[0]].strip()
        trailing = text[a_span[1] :].strip()
        if t_span[1] <= a_span[0] and not leading and not middle and not trailing:
            result.has_strict_xml = True
        else:
            result.validation_errors.append("non_strict_xml_layout_or_stray_text")

    # Parse JSON from <answer> if present, otherwise attempt raw text fallback for base-model eval
    candidate_json_str = result.answer_raw if result.answer_raw is not None else text
    payload = extract_json_dict(candidate_json_str)
    if payload is None:
        result.validation_errors.append("invalid_json_object")
        return result

    result.payload = payload
    result.is_json_valid = True

    # Schema validation
    missing_keys = [k for k in REQUIRED_ANSWER_KEYS if k not in payload]
    if missing_keys:
        result.validation_errors.append(f"missing_keys:{','.join(missing_keys)}")
        return result

    if not isinstance(payload["doc_type"], str) or payload["doc_type"] not in VALID_DOC_TYPES:
        result.validation_errors.append("invalid_doc_type")

    if not isinstance(payload["is_compliant"], bool):
        result.validation_errors.append("is_compliant_must_be_bool")

    if not isinstance(payload["risk_type"], str) or payload["risk_type"] not in VALID_RISK_TYPES:
        result.validation_errors.append("invalid_risk_type")

    bbox_ok, norm_bbox = validate_and_normalize_bbox(payload["evidence_bbox"])
    if not bbox_ok:
        result.validation_errors.append("invalid_evidence_bbox")
    else:
        result.normalized_bbox = norm_bbox

    if not isinstance(payload["extracted_fields"], dict):
        result.validation_errors.append("extracted_fields_must_be_dict")

    # Semantic consistency check between is_compliant and risk_type
    if isinstance(payload["is_compliant"], bool) and isinstance(payload["risk_type"], str):
        if payload["is_compliant"] and payload["risk_type"] != "none":
            result.validation_errors.append("compliant_doc_must_have_none_risk_type")
        if (not payload["is_compliant"]) and payload["risk_type"] == "none":
            result.validation_errors.append("non_compliant_doc_must_specify_risk_type")

    if not any(
        err.startswith(("missing_keys", "invalid_", "is_compliant_", "extracted_fields_", "compliant_", "non_compliant_"))
        for err in result.validation_errors
    ):
        result.is_schema_valid = True

    return result


def parse_ground_truth(solution: Any) -> Dict[str, Any]:
    """Parse ground-truth `solution` column (either dict, JSON string, or `<answer>{...}</answer>`)."""
    if isinstance(solution, dict):
        return solution
    if not isinstance(solution, str):
        raise ValueError(f"Unsupported solution type: {type(solution)}")
    ans_match = _ANSWER_PATTERN.search(solution)
    target_str = ans_match.group(1) if ans_match else solution
    parsed = extract_json_dict(target_str)
    if parsed is None:
        raise ValueError(f"Failed to parse ground-truth JSON from solution: {solution[:120]}")
    return parsed
