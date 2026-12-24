"""End-to-end integration test: dataset build -> evaluation -> Bad-Case report -> Pareto plot."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docguard.data.build_datasets import build_all_splits
from docguard.eval.evaluate_predictions import evaluate_file
from docguard.eval.plot_pareto import render_ablation_figure_and_tables


class TestEndToEndPipeline(unittest.TestCase):
    def test_full_local_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            out_dir = root / "outputs"

            stats = build_all_splits(
                output_dir=data_dir,
                sft_train=6,
                dpo_train=6,
                grpo_train=6,
                val_size=3,
                test_size=9,
                cord_real_samples=0,
                seed=123,
            )
            self.assertEqual(stats["sft_train"], 6)
            self.assertEqual(stats["test_eval"], 9)

            test_path = data_dir / "test_eval.jsonl"
            test_rows = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line]

            # Verify every generated image exists on disk and solution is valid JSON
            for row in test_rows:
                img_file = Path(row["images"][0])
                self.assertTrue(img_file.is_file())
                sol = json.loads(row["solution"])
                self.assertIn("doc_type", sol)

            # Simulate 2 models: imperfect baseline vs oracle GRPO predictions
            base_preds_path = out_dir / "preds_base.jsonl"
            grpo_preds_path = out_dir / "preds_grpo.jsonl"
            out_dir.mkdir(parents=True, exist_ok=True)

            with base_preds_path.open("w", encoding="utf-8") as fb, grpo_preds_path.open("w", encoding="utf-8") as fg:
                for idx, row in enumerate(test_rows):
                    sol = json.loads(row["solution"])
                    oracle_resp = (
                        "<think>Deliberate spatial inspection across header, fields, and corners confirms ground truth.</think>"
                        f"<answer>{json.dumps(sol)}</answer>"
                    )
                    fg.write(json.dumps({"response": oracle_resp}) + "\n")

                    if idx % 2 == 0:
                        fb.write(json.dumps({"response": "Unformatted plain text guess"}) + "\n")
                    else:
                        bad_sol = dict(sol, evidence_bbox=[10, 10, 80, 80])
                        fb.write(json.dumps({"response": f"<think>Quick guess.</think><answer>{json.dumps(bad_sol)}</answer>"}) + "\n")

            summary_json = out_dir / "eval_summary.json"
            autopsy_base = out_dir / "autopsy_base.md"
            s_base = evaluate_file("Base-7B", base_preds_path, test_path, summary_json, autopsy_base)
            s_grpo = evaluate_file("Full-GRPO (4D RLVR)", grpo_preds_path, test_path, summary_json)

            self.assertAlmostEqual(s_grpo["risk_macro_f1"], 100.0)
            self.assertAlmostEqual(s_grpo["ungrounded_hallucination_rate"], 0.0)
            self.assertLess(s_base["risk_macro_f1"], s_grpo["risk_macro_f1"])
            self.assertTrue(autopsy_base.is_file())

            fig_path = out_dir / "ablation.png"
            table_path = out_dir / "table.md"
            render_ablation_figure_and_tables(summary_json, fig_path, table_path)
            self.assertTrue(fig_path.is_file())
            self.assertTrue(fig_path.with_suffix(".pdf").is_file())
            self.assertTrue(table_path.is_file())


if __name__ == "__main__":
    unittest.main()
