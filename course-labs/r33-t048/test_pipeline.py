"""Unit tests for R33-T048 error-analysis report pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import pipeline


class ErrorAnalysisReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = pipeline.load_fixture()
        self.splits = pipeline.build_splits(self.fixture)
        self.model = pipeline.fit_attribute_regressor(self.splits["train"])

    def test_fixture_contract_and_train_val_test_separation(self) -> None:
        self.assertEqual(len(self.fixture), 6)
        self.assertEqual([r["x1"] for r in self.fixture], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertTrue(all(r["x2"] == 1.0 for r in self.fixture))
        self.assertEqual([r["target"] for r in self.fixture], [1.0, 3.0, 5.0, 7.0, 9.0, 11.0])

        self.assertEqual([r["record_id"] for r in self.splits["train"]], ["r1", "r2", "r3", "r4"])
        self.assertEqual([r["record_id"] for r in self.splits["val"]], ["r5"])
        self.assertEqual([r["record_id"] for r in self.splits["test"]], ["r6"])
        self.assertAlmostEqual(self.model["slope"], 2.0, places=9)
        self.assertAlmostEqual(self.model["intercept"], 1.0, places=9)

    def test_correct_predictions_omitted_from_error_rows(self) -> None:
        clean_report = pipeline.build_error_analysis_report(
            self.splits, self.model, injected_errors={}
        )
        self.assertEqual(clean_report["error_rows"], [])
        self.assertEqual(clean_report["summary"]["total_evaluated"], 2)
        self.assertEqual(clean_report["summary"]["correct_count"], 2)
        self.assertEqual(clean_report["summary"]["error_count"], 0)
        self.assertEqual(clean_report["summary"]["counts_by_reason"], {})

    def test_injected_wrong_prediction_appears_and_counts_match(self) -> None:
        report = pipeline.run_pipeline({"r6": (5.0, "deliberate_wrong_prediction")})
        rows = report["error_rows"]
        summary = report["summary"]

        # Only r6 is wrong; r5 is correct and must not appear in error_rows.
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["record_id"], "r6")
        self.assertEqual(rows[0]["expected"], 11.0)
        self.assertEqual(rows[0]["predicted"], 5.0)
        self.assertEqual(rows[0]["reason_category"], "deliberate_wrong_prediction")

        self.assertEqual(summary["total_evaluated"], 2)
        self.assertEqual(summary["correct_count"], 1)
        self.assertEqual(summary["error_count"], len(rows))
        self.assertEqual(sum(summary["counts_by_reason"].values()), len(rows))
        self.assertEqual(summary["counts_by_reason"], {"deliberate_wrong_prediction": 1})

    def test_failure_cases_zero_denominator_and_invalid_override(self) -> None:
        with self.assertRaises(pipeline.ErrorAnalysisError):
            pipeline.compute_combined_attribute({"record_id": "bad", "x1": 2.0, "x2": 0.0})

        with self.assertRaises(pipeline.ErrorAnalysisError):
            pipeline.build_error_analysis_report(
                self.splits,
                self.model,
                injected_errors={"r99": (0.0, "missing_id")},
            )


if __name__ == "__main__":
    unittest.main()
