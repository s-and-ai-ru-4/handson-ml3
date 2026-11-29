import math
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestAxisOrientationSmokeRun(unittest.TestCase):
    def test_fixture_matches_contract(self):
        rows = pipeline.load_fixture()
        self.assertEqual(len(rows), 8)
        self.assertEqual([r["record_id"] for r in rows], [f"r{i}" for i in range(1, 9)])
        self.assertEqual([int(r["x1"]) for r in rows], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1.0 for r in rows))
        self.assertEqual([r["label"] for r in rows], [0, 0, 0, 0, 1, 1, 1, 1])

    def test_stratified_group_disjoint_split(self):
        rows = pipeline.load_fixture()
        splits = pipeline.make_stratified_split(rows)

        self.assertEqual([r["record_id"] for r in splits["train"]], ["r1", "r4", "r5", "r8"])
        self.assertEqual([r["record_id"] for r in splits["val"]], ["r2", "r6"])
        self.assertEqual([r["record_id"] for r in splits["test"]], ["r3", "r7"])

        train_groups = {r["group_id"] for r in splits["train"]}
        val_groups = {r["group_id"] for r in splits["val"]}
        test_groups = {r["group_id"] for r in splits["test"]}
        self.assertTrue(train_groups.isdisjoint(val_groups))
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertTrue(val_groups.isdisjoint(test_groups))

        for subset in splits.values():
            self.assertEqual({r["label"] for r in subset}, {0, 1})

    def test_smoke_run_outputs_and_rotation_step_count(self):
        unrotated = pipeline.run_smoke_test(seed=42, angle_deg=0.0)
        rotated = pipeline.run_smoke_test(seed=42, angle_deg=45.0)
        repeat = pipeline.run_smoke_test(seed=42, angle_deg=0.0)

        self.assertEqual(unrotated, repeat)
        self.assertEqual(unrotated["data_source"], "synthetic_smoke_fixture_only")
        self.assertFalse(unrotated["model"]["is_naive_baseline"])
        self.assertEqual(unrotated["model"]["epochs"], 1)

        # With x2=1 constant, only x1 yields 3 candidate thresholds; rotating 45 deg
        # spreads values across both axes and doubles candidate thresholds to 6.
        self.assertEqual(unrotated["model"]["step_count"], 3)
        self.assertEqual(rotated["model"]["step_count"], 6)
        self.assertLessEqual(rotated["model"]["step_count"], pipeline.MAX_STEPS)

        test_out = unrotated["splits"]["test"]
        self.assertEqual(test_out["pred_shape"], [2])
        self.assertEqual(test_out["proba_shape"], [2, 2])
        self.assertEqual(test_out["predictions"], [0, 1])
        self.assertTrue(math.isfinite(test_out["log_loss"]))
        self.assertAlmostEqual(test_out["log_loss"], 0.182322, places=5)

    def test_naive_baseline_is_explicitly_labelled(self):
        res = pipeline.run_smoke_test(seed=42, naive=True)
        self.assertTrue(res["model"]["is_naive_baseline"])
        self.assertEqual(res["model"]["model_type"], "constant_majority_baseline")
        self.assertEqual(res["model"]["step_count"], 1)
        self.assertEqual(res["splits"]["test"]["predictions"], [0, 0])
        self.assertTrue(math.isfinite(res["splits"]["test"]["log_loss"]))

    def test_rejects_invalid_inputs_and_budget_violations(self):
        rows = pipeline.load_fixture()
        splits = pipeline.make_stratified_split(rows)

        with self.assertRaises(ValueError):
            pipeline.fit_decision_stump(splits["train"], max_steps=21)

        too_many = [
            {"record_id": f"s{i}", "group_id": "g1", "x1": float(i), "x2": 1.0, "label": i % 2}
            for i in range(33)
        ]
        with self.assertRaises(ValueError):
            pipeline.validate_rows(too_many)

        bad_nan = [dict(rows[0], x1=float("nan"))]
        with self.assertRaises(ValueError):
            pipeline.validate_rows(bad_nan)

        leaky_groups = {"train": ("g1", "g2"), "val": ("g2", "g3"), "test": ("g4",)}
        with self.assertRaises(ValueError):
            pipeline.make_stratified_split(rows, split_groups=leaky_groups)


if __name__ == "__main__":
    unittest.main()
