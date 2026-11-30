"""Unit tests for R33-T050 bounded CPU image pipeline smoke test."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import pipeline


class BoundedSmokeRunTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = pipeline.load_fixture()
        self.splits = pipeline.build_splits(self.fixture)

    def test_fixture_contract_and_group_disjoint_splits(self) -> None:
        records = self.fixture["records"]
        self.assertEqual(len(records), 6)
        self.assertLessEqual(len(records), pipeline.MAX_SAMPLES)
        self.assertEqual(sum(1 for r in records if r["label"] == 0), 3)
        self.assertEqual(sum(1 for r in records if r["label"] == 1), 3)
        self.assertEqual([r["record_id"] for r in self.splits["train"]], ["img_01", "img_04"])
        self.assertEqual([r["record_id"] for r in self.splits["val"]], ["img_02", "img_05"])
        self.assertEqual([r["record_id"] for r in self.splits["test"]], ["img_03", "img_06"])

    def test_bounded_smoke_run_has_finite_outputs_expected_shapes_and_step_count(self) -> None:
        report = pipeline.run_smoke_test(epochs=1, max_steps=20, batch_size=1, seed=pipeline.SEED)
        self.assertTrue(report["all_outputs_finite"])
        self.assertTrue(math.isfinite(report["final_loss"]))
        self.assertEqual(report["epoch_count"], 1)
        self.assertEqual(report["step_count"], 2)
        self.assertLessEqual(report["step_count"], pipeline.MAX_STEPS)
        self.assertFalse(report["requires_gpu_or_credentials"])

        for split_name in ("val", "test"):
            ev = report["evaluations"][split_name]
            self.assertEqual(ev["prediction_shape"], [2])
            self.assertTrue(ev["constant_baseline_is_naive"])
            self.assertTrue(all(math.isfinite(p) for p in ev["model_probabilities"]))

    def test_deterministic_seed_produces_identical_losses_and_predictions(self) -> None:
        run_a = pipeline.run_smoke_test(epochs=1, max_steps=20, batch_size=1, seed=42)
        run_b = pipeline.run_smoke_test(epochs=1, max_steps=20, batch_size=1, seed=42)
        self.assertEqual(run_a["step_losses"], run_b["step_losses"])
        self.assertEqual(run_a["evaluations"], run_b["evaluations"])

    def test_rejects_out_of_bounds_epochs_steps_and_samples(self) -> None:
        with self.assertRaises(pipeline.SmokeTestError):
            pipeline.run_smoke_test(epochs=2)

        with self.assertRaises(pipeline.SmokeTestError):
            pipeline.run_smoke_test(max_steps=21)

        too_many = [dict(self.fixture["records"][0], record_id=f"extra_{i}") for i in range(33)]
        with self.assertRaises(pipeline.SmokeTestError):
            list(pipeline.iter_prefetched_batches(too_many))


if __name__ == "__main__":
    unittest.main()
