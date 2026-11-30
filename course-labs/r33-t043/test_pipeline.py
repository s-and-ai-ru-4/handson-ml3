"""Unit tests for R33-T043 majority-class baseline and LeakyReLU comparison."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import IS_SYNTHETIC, RECORDS, SCHEMA, SPLIT_GROUPS
from pipeline import (
    LeakyReLUClassifier,
    MajorityClassBaseline,
    run_baseline_comparison,
    split_by_groups,
)


class TestR33T043(unittest.TestCase):
    """Offline, CPU-only bounded verification tests for R33-T043."""

    def test_synthetic_fixture_schema_and_pixels(self):
        self.assertTrue(IS_SYNTHETIC)
        self.assertEqual(SCHEMA, ("record_id", "group_id", "pixels", "label"))
        self.assertEqual(len(RECORDS), 6)

        zeros = [r for r in RECORDS if r["label"] == 0]
        diagonals = [r for r in RECORDS if r["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(diagonals), 3)
        self.assertEqual(len({r["record_id"] for r in RECORDS}), 6)
        self.assertTrue(all(isinstance(r["group_id"], str) and r["group_id"] for r in RECORDS))

        for record in zeros:
            self.assertEqual(record["pixels"], [[0] * 4 for _ in range(4)])

        expected_diag = [[255 if i == j else 0 for j in range(4)] for i in range(4)]
        for record in diagonals:
            self.assertEqual(record["pixels"], expected_diag)

    def test_explicit_group_disjoint_splits(self):
        splits = split_by_groups(RECORDS, SPLIT_GROUPS)
        self.assertEqual([r["record_id"] for r in splits["train"]], ["img_1", "img_2", "img_4"])
        self.assertEqual([r["record_id"] for r in splits["validation"]], ["img_5"])
        self.assertEqual([r["record_id"] for r in splits["test"]], ["img_3", "img_6"])

        train_groups = {r["group_id"] for r in splits["train"]}
        val_groups = {r["group_id"] for r in splits["validation"]}
        test_groups = {r["group_id"] for r in splits["test"]}
        self.assertTrue(train_groups.isdisjoint(val_groups))
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertTrue(val_groups.isdisjoint(test_groups))

    def test_majority_baseline_uses_only_train_and_evaluates_held_out(self):
        splits = split_by_groups(RECORDS, SPLIT_GROUPS)
        baseline = MajorityClassBaseline().fit(splits["train"])
        self.assertTrue(baseline.is_naive_baseline)
        self.assertEqual(baseline.class_counts_, {0: 2, 1: 1})
        self.assertEqual(baseline.majority_class_, 0)

        val_preds = baseline.predict(splits["validation"])
        test_preds = baseline.predict(splits["test"])
        self.assertEqual(val_preds, [0])
        self.assertEqual(test_preds, [0, 0])

        # Held-out predictions must never mutate learned training statistics.
        all_ones_probe = [copy.deepcopy(splits["validation"][0]) for _ in range(5)]
        for idx, rec in enumerate(all_ones_probe):
            rec["record_id"] = f"probe_{idx}"
        self.assertEqual(baseline.predict(all_ones_probe), [0] * 5)
        self.assertEqual(baseline.majority_class_, 0)
        self.assertEqual(baseline.class_counts_, {0: 2, 1: 1})

    def test_baseline_comparison_is_deterministic_with_fixed_seed(self):
        first = run_baseline_comparison(RECORDS, SPLIT_GROUPS, seed=42)
        second = run_baseline_comparison(RECORDS, SPLIT_GROUPS, seed=42)
        self.assertEqual(first, second)

        self.assertTrue(first["majority_baseline"]["is_naive_baseline"])
        self.assertEqual(first["majority_baseline"]["validation"]["accuracy"], 0.0)
        self.assertEqual(first["majority_baseline"]["test"]["y_pred"], [0, 0])
        self.assertEqual(first["majority_baseline"]["test"]["accuracy"], 0.5)

        self.assertFalse(first["leaky_relu_model"]["is_naive_baseline"])
        self.assertEqual(first["leaky_relu_model"]["validation"]["y_pred"], [1])
        self.assertEqual(first["leaky_relu_model"]["validation"]["accuracy"], 1.0)
        self.assertEqual(first["leaky_relu_model"]["test"]["y_pred"], [0, 1])
        self.assertEqual(first["leaky_relu_model"]["test"]["accuracy"], 1.0)

    def test_failure_cases_and_leakage_are_rejected(self):
        with self.assertRaises(RuntimeError):
            MajorityClassBaseline().predict(RECORDS)

        with self.assertRaises(RuntimeError):
            LeakyReLUClassifier(seed=42).predict(RECORDS)

        leaked_groups = {
            "train": ["g_train_a", "g_train_b"],
            "validation": ["g_val", "g_train_a"],
            "test": ["g_test"],
        }
        with self.assertRaises(ValueError):
            split_by_groups(RECORDS, leaked_groups)

        dup_records = list(RECORDS)
        dup_records[5] = dict(dup_records[5], record_id="img_1")
        with self.assertRaises(ValueError):
            split_by_groups(dup_records, SPLIT_GROUPS)

        bad_pixel_records = copy.deepcopy(list(RECORDS))
        bad_pixel_records[0]["pixels"][0][0] = 300
        with self.assertRaises(ValueError):
            split_by_groups(bad_pixel_records, SPLIT_GROUPS)


if __name__ == "__main__":
    unittest.main()
