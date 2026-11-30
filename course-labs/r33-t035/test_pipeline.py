import inspect
import math
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestPreprocessingContract(unittest.TestCase):
    def test_literal_fixture_and_fixed_centroid_assignments(self):
        rows = pipeline.load_fixture()
        self.assertEqual(len(rows), 6)
        coords = [(r["x1"], r["x2"]) for r in rows]
        self.assertEqual(
            coords,
            [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (5.0, 5.0), (5.0, 6.0), (6.0, 5.0)],
        )

        assignments = pipeline.assign_nearest_centroids(rows, centroids=((0.0, 0.0), (5.0, 5.0)))
        self.assertEqual(assignments, [0, 0, 0, 1, 1, 1])

    def test_output_values_dtype_and_shape_asserted(self):
        out = pipeline.run_pipeline(seed=42)
        self.assertTrue(out["is_synthetic_smoke_fixture"])
        self.assertEqual(out["fitted_scaler_params"]["mean"], [2.5, 3.0])
        expected_std_x2 = math.sqrt(6.5)
        self.assertAlmostEqual(out["fitted_scaler_params"]["std"][0], 2.5)
        self.assertAlmostEqual(out["fitted_scaler_params"]["std"][1], expected_std_x2)

        test_scaled = out["scaled_outputs"]["test"]
        self.assertEqual(test_scaled["dtype"], "float64")
        self.assertEqual(test_scaled["shape"], [1, 2])
        self.assertAlmostEqual(test_scaled["values"][0][0], (6.0 - 2.5) / 2.5)
        self.assertAlmostEqual(test_scaled["values"][0][1], (5.0 - 3.0) / expected_std_x2)
        self.assertTrue(all(isinstance(v, float) for row in test_scaled["values"] for v in row))

        all_scaled = out["scaled_outputs"]["all"]
        self.assertEqual(all_scaled["dtype"], "float64")
        self.assertEqual(all_scaled["shape"], [6, 2])
        self.assertEqual(out["fixed_centroids_assignments"], [0, 0, 0, 1, 1, 1])

    def test_fitting_on_heldout_impossible_through_public_transform_interface(self):
        rows = pipeline.load_fixture()
        splits = pipeline.split_records(rows)
        scaler = pipeline.TrainOnlyStandardScaler(allowed_train_ids=pipeline.SPLIT_IDS["train"])
        scaler.fit(splits["train"], split_name="train")

        # Public transform signature accepts only rows (no fit/refit parameter)
        sig = inspect.signature(scaler.transform)
        self.assertEqual(list(sig.parameters.keys()), ["rows"])

        mean_before = scaler.mean_
        std_before = scaler.std_
        extreme_heldout = [{"record_id": "p_extreme", "x1": 10000.0, "x2": -10000.0}]
        transformed = scaler.transform(extreme_heldout)

        self.assertEqual(scaler.mean_, mean_before)
        self.assertEqual(scaler.std_, std_before)
        self.assertEqual(transformed["dtype"], "float64")
        self.assertEqual(transformed["shape"], (1, 2))
        self.assertAlmostEqual(transformed["values"][0][0], (10000.0 - 2.5) / 2.5)

    def test_deliberate_contamination_fixture_is_rejected(self):
        rows = pipeline.load_fixture()
        splits = pipeline.split_records(rows)

        # 1. Passing held-out test row into fit() must fail
        scaler = pipeline.TrainOnlyStandardScaler(allowed_train_ids=pipeline.SPLIT_IDS["train"])
        contaminated_train = splits["train"] + splits["test"]
        with self.assertRaises(ValueError) as ctx1:
            scaler.fit(contaminated_train, split_name="train")
        self.assertIn("Contamination detected", str(ctx1.exception))

        # 2. Explicitly calling fit() with non-train split_name must fail
        with self.assertRaises(ValueError) as ctx2:
            scaler.fit(splits["test"], split_name="test")
        self.assertIn("non-training split", str(ctx2.exception))

        # 3. Overlapping record IDs between train and eval splits must fail
        with self.assertRaises(ValueError) as ctx3:
            pipeline.validate_no_contamination(splits["train"], [splits["train"][0], splits["test"][0]])
        self.assertIn("Contamination detected", str(ctx3.exception))


if __name__ == "__main__":
    unittest.main()
