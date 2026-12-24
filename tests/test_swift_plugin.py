"""Unit tests for ms-swift external_plugins ORM registration & batch broadcasting."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docguard.swift_plugin import orms


class TestSwiftPluginContract(unittest.TestCase):
    def test_all_five_orms_registered(self) -> None:
        expected = {
            "docguard_format",
            "docguard_field_f1",
            "docguard_bbox_iou",
            "docguard_length_reg",
            "docguard_composite",
        }
        self.assertTrue(expected.issubset(set(orms.keys())))

    def test_batch_orm_execution_matches_rollout_signature(self) -> None:
        gt = json.dumps({
            "doc_type": "medical_lab_report",
            "is_compliant": False,
            "risk_type": "critical_abnormal_value",
            "evidence_bbox": [320, 180, 490, 230],
            "extracted_fields": {
                "report_id": "LAB-2026111",
                "test_item": "Serum Potassium",
                "measured_value": "6.9",
                "reference_range": "3.5-5.3 mmol/L",
            },
        })
        good_out = (
            "<think>1. Category: `medical_lab_report`. 2. Extracted Potassium=6.9 vs 3.5-5.3. "
            "3. Critical alert localized at [320, 180, 490, 230].</think>\n"
            f"<answer>{gt}</answer>"
        )
        bad_out = "Sorry, I cannot read this lab sheet."

        completions = [good_out, bad_out]
        solutions = [gt, gt]

        fmt_scores = orms["docguard_format"]()(completions, solution=solutions, extra_col=["a", "b"])
        fld_scores = orms["docguard_field_f1"]()(completions, solution=solutions)
        iou_scores = orms["docguard_bbox_iou"]()(completions, solution=solutions)
        comp_scores = orms["docguard_composite"]()(completions, solution=solutions)

        self.assertEqual(len(fmt_scores), 2)
        self.assertAlmostEqual(fmt_scores[0], 1.0)
        self.assertEqual(fmt_scores[1], 0.0)
        self.assertAlmostEqual(fld_scores[0], 1.0)
        self.assertEqual(fld_scores[1], 0.0)
        self.assertAlmostEqual(iou_scores[0], 1.0)
        self.assertAlmostEqual(comp_scores[0], 1.0)
        self.assertEqual(comp_scores[1], 0.0)


if __name__ == "__main__":
    unittest.main()
