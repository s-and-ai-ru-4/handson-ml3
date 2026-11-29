import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestAdaBoostErrorReport(unittest.TestCase):
    def test_fixture_and_stratified_splits(self):
        rows = pipeline.load_fixture()
        self.assertEqual(len(rows), 8)
        self.assertEqual([r["record_id"] for r in rows], [f"s{i}" for i in range(1, 9)])
        self.assertEqual([int(r["x1"]) for r in rows], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1.0 for r in rows))
        self.assertEqual([r["label"] for r in rows], [0, 0, 0, 0, 1, 1, 1, 1])

        splits = pipeline.split_fixture(rows)
        self.assertEqual([r["record_id"] for r in splits["train"]], ["s1", "s4", "s5", "s8"])
        self.assertEqual([r["record_id"] for r in splits["val"]], ["s2", "s6"])
        self.assertEqual([r["record_id"] for r in splits["test"]], ["s3", "s7"])

    def test_injected_error_present_and_correct_prediction_excluded(self):
        out = pipeline.run_error_analysis(seed=42, inject_wrong_id="s3")

        clean = out["clean_test_report"]
        self.assertEqual(clean["error_rows"], [])
        self.assertEqual(clean["summary"]["error_count"], 0)
        self.assertEqual(clean["summary"]["correct_count"], 2)

        injected = out["injected_test_report"]
        self.assertEqual(injected["data_source"], "synthetic_classification_fixture_only")
        self.assertEqual(len(injected["error_rows"]), 1)
        self.assertEqual(
            injected["error_rows"][0],
            {
                "record_id": "s3",
                "expected_value": 0,
                "predicted_value": 1,
                "reason_category": "injected_prediction_override",
            },
        )

        reported_ids = {row["record_id"] for row in injected["error_rows"]}
        self.assertIn("s3", reported_ids)
        self.assertNotIn("s7", reported_ids)

        summary = injected["summary"]
        self.assertEqual(summary["total_evaluated"], 2)
        self.assertEqual(summary["error_count"], len(injected["error_rows"]))
        self.assertEqual(summary["correct_count"], 1)
        self.assertEqual(summary["false_positives"], 1)
        self.assertEqual(summary["false_negatives"], 0)
        self.assertEqual(sum(summary["counts_by_reason"].values()), summary["error_count"])

    def test_model_error_reason_categories(self):
        rows = pipeline.load_fixture()
        splits = pipeline.split_fixture(rows)
        model = pipeline.fit_adaboost(splits["train"], n_estimators=3, seed=42)

        # Force a boundary mistake at x1=3.0 (within 1.0 of boundary_x1=3.5) and
        # an out-of-range mistake at x1=9.0 (> train_x1_max=7.0).
        probe_rows = [
            {"record_id": "p_near", "group_id": "grp_d", "x1": 3.0, "x2": 1.0, "label": 0},
            {"record_id": "p_far", "group_id": "grp_d", "x1": 9.0, "x2": 1.0, "label": 1},
            {"record_id": "p_ok", "group_id": "grp_d", "x1": 6.0, "x2": 1.0, "label": 1},
        ]
        report = pipeline.build_error_report(
            probe_rows,
            predictions=[1, 0, 1],
            margins=[0.1, -0.2, 0.9],
            model=model,
        )
        self.assertEqual(report["summary"]["error_count"], 2)
        self.assertEqual(report["summary"]["false_positives"], 1)
        self.assertEqual(report["summary"]["false_negatives"], 1)
        by_id = {r["record_id"]: r["reason_category"] for r in report["error_rows"]}
        self.assertEqual(by_id, {"p_near": "boundary_margin", "p_far": "out_of_train_range"})

    def test_rejects_invalid_report_arguments(self):
        rows = pipeline.load_fixture()
        splits = pipeline.split_fixture(rows)
        model = pipeline.fit_adaboost(splits["train"], seed=42)

        with self.assertRaises(ValueError):
            pipeline.build_error_report(splits["test"], [0], [0.5, 0.5], model)

        with self.assertRaises(ValueError):
            pipeline.build_error_report(
                splits["test"], [0, 1], [-0.8, 0.8], model, inject_wrong_id="missing_id"
            )

        with self.assertRaises(ValueError):
            pipeline.build_error_report(splits["test"], [0, 2], [-0.8, 0.8], model)


if __name__ == "__main__":
    unittest.main()
