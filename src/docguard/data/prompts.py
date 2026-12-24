"""Unified System and User Prompts for Grounded Document Compliance & Structured OCR."""

from __future__ import annotations

SYSTEM_PROMPT = """You are a precise multimodal document compliance auditor and structured information extraction assistant.
Given a document image, perform deliberate spatial inspection before outputting your final structured decision.

Follow this exact output format:
<think>
1. Identify the document category (`merchant_ad`, `retail_receipt`, or `medical_lab_report`).
2. Read the key fields accurately from the visual text.
3. Inspect the entire image for compliance anomalies (`watermark_overlay`, `price_tampering`, `prohibited_claim`, or `critical_abnormal_value`). If an anomaly exists, localize its tight bounding box `[x1, y1, x2, y2]` in 0-1000 normalized coordinates.
</think>
<answer>
{
  "doc_type": "merchant_ad | retail_receipt | medical_lab_report",
  "is_compliant": true or false,
  "risk_type": "none | watermark_overlay | price_tampering | prohibited_claim | critical_abnormal_value",
  "evidence_bbox": [x1, y1, x2, y2] or [],
  "extracted_fields": { ... }
}
</answer>

Rules:
- All bounding box coordinates MUST be integers normalized to [0, 1000] relative to image width and height.
- When `is_compliant` is `true`, `risk_type` MUST be `"none"` and `evidence_bbox` MUST be `[]`.
- Do NOT output any text outside `<think>...</think>` and `<answer>...</answer>`."""

DOC_FIELD_SPECS = {
    "merchant_ad": "Required `extracted_fields` keys: `merchant_name`, `headline`, `promo_price`.",
    "retail_receipt": "Required `extracted_fields` keys: `store_name`, `receipt_id`, `total_amount`.",
    "medical_lab_report": "Required `extracted_fields` keys: `report_id`, `test_item`, `measured_value`, `reference_range`.",
}


def build_user_prompt(hint_schema: bool = True) -> str:
    """Construct the `<image>`-prefixed user query for Qwen2.5-VL."""
    base = (
        "<image>\n"
        "Audit this image for visual compliance risks and extract its core structured fields.\n"
        "Depending on the detected `doc_type`, populate `extracted_fields` using the exact canonical keys:\n"
        "- `merchant_ad`: `merchant_name`, `headline`, `promo_price`\n"
        "- `retail_receipt`: `store_name`, `receipt_id`, `total_amount`\n"
        "- `medical_lab_report`: `report_id`, `test_item`, `measured_value`, `reference_range`\n"
        "Provide spatial reasoning inside `<think></think>` and strict JSON inside `<answer></answer>`."
    )
    return base if hint_schema else "<image>\nAudit this document image and output grounded JSON."
