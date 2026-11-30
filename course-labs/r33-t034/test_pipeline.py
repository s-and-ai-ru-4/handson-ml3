import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestNlpMetricVerification(unittest.TestCase):
    def test_fixture_contract_matches_literal_records(self):
        rows = pipeline.load_fixture()
        self.assertEqual(len(rows), 6)
        self.assertEqual([r["record_id"] for r in rows], ["t1", "t2", "t3", "t4", "t5", "t6"])
        self.assertEqual(
            [r["text"] for r in rows],
            ["red apple", "green apple", "blue sky", "dark sky", "red fruit", "blue cloud"],
        )
        self.assertEqual([r["label"] for r in rows], [1, 1, 0, 0, 1, 0])

    def test_canonical_classification_and_regression_metric_examples(self):
        y_true = [1, 1, 0, 0]
        y_pred = [1, 0, 1, 0]
        binary = pipeline.compute_binary_metrics(y_true, y_pred)
        xcheck = pipeline.cross_check_binary_metrics(y_true, y_pred)

        self.assertAlmostEqual(binary["precision"], 0.5)
        self.assertAlmostEqual(binary["recall"], 0.5)
        self.assertAlmostEqual(binary["f1"], 0.5)
        self.assertAlmostEqual(binary["accuracy"], 0.5)
        self.assertAlmostEqual(binary["precision"], xcheck["precision"])
        self.assertAlmostEqual(binary["recall"], xcheck["recall"])
        self.assertAlmostEqual(binary["f1"], xcheck["f1"])

        mae = pipeline.compute_regression_mae([1, 2, 3], [1, 3, 2])
        self.assertAlmostEqual(mae, 2.0 / 3.0)

    def test_zero_denominator_and_averaging_behavior(self):
        # All-zero predictions -> TP+FP == 0 -> precision zero-denominator
        no_pos_pred = pipeline.compute_binary_metrics([1, 0, 1, 0], [0, 0, 0, 0], zero_division=0.0)
        self.assertEqual(no_pos_pred["precision"], 0.0)
        self.assertEqual(no_pos_pred["recall"], 0.0)
        self.assertTrue(no_pos_pred["zero_denominator_flags"]["precision"])
        self.assertFalse(no_pos_pred["zero_denominator_flags"]["recall"])
        self.assertTrue(no_pos_pred["zero_denominator_flags"]["f1"])

        with self.assertRaises(ZeroDivisionError):
            pipeline.compute_binary_metrics([1, 0, 1, 0], [0, 0, 0, 0], zero_division="raise")

        # All-zero truth -> TP+FN == 0 -> recall zero-denominator
        no_pos_true = pipeline.compute_binary_metrics([0, 0, 0, 0], [1, 0, 0, 0], zero_division=0.0)
        self.assertEqual(no_pos_true["recall"], 0.0)
        self.assertTrue(no_pos_true["zero_denominator_flags"]["recall"])

        # Macro vs binary averaging on imbalanced predictions
        macro = pipeline.compute_macro_metrics([1, 1, 0, 0], [1, 0, 0, 0])
        self.assertEqual(macro["averaging"], "macro")
        self.assertAlmostEqual(macro["precision"], (1.0 + (2.0 / 3.0)) / 2.0)
        self.assertAlmostEqual(macro["recall"], (0.5 + 1.0) / 2.0)

    def test_disjoint_splits_and_heldout_fixture_evaluation(self):
        out = pipeline.run_pipeline(seed=42)
        self.assertTrue(out["is_synthetic_smoke_fixture"])
        splits = out["split_record_ids"]
        self.assertEqual(splits["train"], ["t1", "t3"])
        self.assertEqual(splits["val"], ["t2", "t4"])
        self.assertEqual(splits["test"], ["t5", "t6"])

        all_ids = splits["train"] + splits["val"] + splits["test"]
        self.assertEqual(len(all_ids), len(set(all_ids)))

        self.assertAlmostEqual(out["val_metrics_binary"]["precision"], 1.0)
        self.assertAlmostEqual(out["val_metrics_binary"]["recall"], 1.0)
        self.assertAlmostEqual(out["test_metrics_binary"]["precision"], 1.0)
        self.assertAlmostEqual(out["test_metrics_binary"]["recall"], 1.0)
        self.assertAlmostEqual(out["test_metrics_macro"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
