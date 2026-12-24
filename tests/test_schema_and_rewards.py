"""Unit tests for XML/JSON schema validation and 4D RLVR reward functions."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docguard.rewards import (
    compute_bbox_giou_reward,
    compute_composite_reward,
    compute_field_f1_reward,
    compute_format_reward,
    compute_iou_and_giou,
    compute_length_reg_reward,
)
from docguard.schema import parse_completion, pixel_bbox_to_norm1000


class TestSchemaAndRewards(unittest.TestCase):
    def setUp(self) -> None:
        self.gt_violation = {
            "doc_type": "retail_receipt",
            "is_compliant": False,
            "risk_type": "price_tampering",
            "evidence_bbox": [650, 420, 910, 480],
            "extracted_fields": {
                "store_name": "Fresh Mart Co.",
                "receipt_id": "RC-882104",
                "total_amount": "328.50",
            },
        }
        self.gt_clean = {
            "doc_type": "merchant_ad",
            "is_compliant": True,
            "risk_type": "none",
            "evidence_bbox": [],
            "extracted_fields": {
                "merchant_name": "CloudNine Coffee",
                "headline": "Buy One Get One Free Handcrafted Latte",
                "promo_price": "29.00",
            },
        }

    def test_pixel_to_norm1000_bounds(self) -> None:
        box = pixel_bbox_to_norm1000((100, 50, 300, 250), width=400, height=500)
        self.assertEqual(box, [250, 100, 750, 500])

    def test_perfect_completion_gets_full_reward(self) -> None:
        ans = json.dumps(self.gt_violation)
        comp = (
            "<think>\n"
            "1. Document Category: `retail_receipt`.\n"
            "2. Field Extraction: store='Fresh Mart Co.', receipt_id='RC-882104', total='$328.50'.\n"
            "3. Spatial Audit: Found tampered price sticker patch strictly at [650, 420, 910, 480].\n"
            "</think>\n"
            f"<answer>\n{ans}\n</answer>"
        )
        scores = compute_composite_reward(comp, self.gt_violation)
        self.assertAlmostEqual(scores["format"], 1.0)
        self.assertAlmostEqual(scores["field_f1"], 1.0)
        self.assertAlmostEqual(scores["bbox_giou"], 1.0)
        self.assertAlmostEqual(scores["length_reg"], 1.0)
        self.assertAlmostEqual(scores["total"], 1.0)

    def test_currency_and_numeric_tolerance_in_field_f1(self) -> None:
        payload = dict(self.gt_violation)
        payload["extracted_fields"] = {
            "store_name": "fresh mart co.",
            "receipt_id": "RC-882104",
            "total_amount": "¥328.5",  # Currency prefix + trailing zero difference
        }
        comp = f"<think>Valid deliberate reasoning steps over visual image regions.</think><answer>{json.dumps(payload)}</answer>"
        self.assertAlmostEqual(compute_field_f1_reward(comp, self.gt_violation), 1.0)

    def test_smooth_giou_provides_monotonic_signal_when_disjoint(self) -> None:
        """Critical RLVR property: even when IoU == 0, closer boxes MUST receive strictly higher reward."""
        gt_box = [700, 700, 900, 900]
        far_box = [50, 50, 200, 200]
        near_box = [480, 480, 680, 680]

        iou_far, giou_far = compute_iou_and_giou(far_box, gt_box)
        iou_near, giou_near = compute_iou_and_giou(near_box, gt_box)
        self.assertEqual(iou_far, 0.0)
        self.assertEqual(iou_near, 0.0)
        self.assertGreater(giou_near, giou_far)

        sol = dict(self.gt_violation, evidence_bbox=gt_box)
        comp_far = f"<think>Checking image regions carefully for tampering.</think><answer>{json.dumps(dict(sol, evidence_bbox=far_box))}</answer>"
        comp_near = f"<think>Checking image regions carefully for tampering.</think><answer>{json.dumps(dict(sol, evidence_bbox=near_box))}</answer>"

        r_far = compute_bbox_giou_reward(comp_far, sol)
        r_near = compute_bbox_giou_reward(comp_near, sol)
        self.assertGreater(r_far, 0.0)
        self.assertGreater(r_near, r_far)

    def test_clean_document_penalizes_false_positive_bbox(self) -> None:
        comp_good = f"<think>Scanned all corners, clean poster.</think><answer>{json.dumps(self.gt_clean)}</answer>"
        bad_payload = dict(self.gt_clean, evidence_bbox=[100, 100, 300, 300])
        comp_fp = f"<think>Scanned all corners.</think><answer>{json.dumps(bad_payload)}</answer>"

        self.assertAlmostEqual(compute_bbox_giou_reward(comp_good, self.gt_clean), 1.0)
        self.assertAlmostEqual(compute_bbox_giou_reward(comp_fp, self.gt_clean), 0.0)

    def test_semantic_contradiction_fails_strict_schema(self) -> None:
        contradictory = {
            "doc_type": "merchant_ad",
            "is_compliant": True,
            "risk_type": "watermark_overlay",  # Contradicts is_compliant=True!
            "evidence_bbox": [],
            "extracted_fields": {},
        }
        parsed = parse_completion(f"<think>Checking layout and compliance rules.</think><answer>{json.dumps(contradictory)}</answer>")
        self.assertTrue(parsed.is_json_valid)
        self.assertFalse(parsed.is_schema_valid)
        self.assertLess(compute_format_reward("", parsed=parsed), 1.0)

    def test_length_regularizer_catches_empty_and_repetition_hacking(self) -> None:
        # 1. Empty shortcutting (<think></think>)
        empty_comp = f"<think></think><answer>{json.dumps(self.gt_clean)}</answer>"
        self.assertEqual(compute_length_reg_reward(empty_comp), 0.0)

        # 2. Degenerate repetition loop inside <think>
        repeated = "check bbox region at corner " * 18
        rep_comp = f"<think>{repeated}</think><answer>{json.dumps(self.gt_clean)}</answer>"
        self.assertLess(compute_length_reg_reward(rep_comp), 0.35)


if __name__ == "__main__":
    unittest.main()
