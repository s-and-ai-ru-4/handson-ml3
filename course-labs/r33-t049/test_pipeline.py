"""Unit tests for R33-T049 robustness and type-conversion checks."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import pipeline


class RobustnessAndTypeConversionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = pipeline.load_fixture()
        self.splits = pipeline.build_splits(self.fixture)
        self.model = pipeline.fit_threshold_classifier(self.splits["train"])
        self.eval_records = self.splits["val"] + self.splits["test"]

    def test_fixture_contract_and_disjoint_splits(self) -> None:
        records = self.fixture["records"]
        self.assertEqual(len(records), 6)
        self.assertEqual(sum(1 for r in records if r["label"] == 0), 3)
        self.assertEqual(sum(1 for r in records if r["label"] == 1), 3)
        self.assertEqual([r["record_id"] for r in self.splits["train"]], ["img_01", "img_04"])
        self.assertEqual([r["record_id"] for r in self.splits["val"]], ["img_02", "img_05"])
        self.assertEqual([r["record_id"] for r in self.splits["test"]], ["img_03", "img_06"])

    def test_record_order_permutation_and_explicit_cast_preserve_aligned_results(self) -> None:
        result = pipeline.run_pipeline()
        expected = {"img_02": 0, "img_05": 1, "img_03": 0, "img_06": 1}
        self.assertEqual(result["baseline_aligned"], expected)
        self.assertEqual(result["permuted_aligned"], expected)
        self.assertEqual(result["casted_aligned"], expected)
        self.assertFalse(result["claims_broad_adversarial_robustness"])

    def test_time_ordered_data_cannot_be_permuted(self) -> None:
        with self.assertRaises(pipeline.TypeConversionError):
            pipeline.permute_records(self.eval_records, seed=pipeline.SEED, is_time_ordered=True)

    def test_rejects_missing_field_shape_mismatch_and_implicit_type_mismatch(self) -> None:
        # Missing field ('pixels')
        with self.assertRaises(pipeline.TypeConversionError):
            pipeline.predict_records(
                self.model,
                [{"record_id": "bad_missing", "group_id": "g3"}],
            )

        # Shape mismatch (4x3 instead of 4x4)
        with self.assertRaises(pipeline.TypeConversionError):
            pipeline.predict_records(
                self.model,
                [{"record_id": "bad_shape", "group_id": "g3", "pixels": [[0, 0, 0]] * 4}],
            )

        # Implicit float in uint8 interface without explicit cast
        with self.assertRaises(pipeline.TypeConversionError):
            pipeline.predict_records(
                self.model,
                [{"record_id": "bad_dtype", "group_id": "g3", "pixels": [[0.5, 0.0, 0.0, 0.0]] * 4}],
                expected_dtype="uint8",
            )

        # Boolean value disguised as int
        with self.assertRaises(pipeline.TypeConversionError):
            pipeline.predict_records(
                self.model,
                [{"record_id": "bad_bool", "group_id": "g3", "pixels": [[True, 0, 0, 0]] + [[0, 0, 0, 0]] * 3}],
                expected_dtype="uint8",
            )


if __name__ == "__main__":
    unittest.main()
