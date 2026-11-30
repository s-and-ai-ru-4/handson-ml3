"""Unit tests for R33-T046 reproducible configuration pipeline."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import pipeline


class ReproducibleConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = pipeline.load_fixture()
        self.config = pipeline.default_config()

    def test_fixture_contract_and_stratified_group_disjoint_splits(self) -> None:
        self.assertEqual(len(self.fixture), 8)
        self.assertEqual([r["x1"] for r in self.fixture], [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertTrue(all(r["x2"] == 1.0 for r in self.fixture))
        self.assertEqual([r["label"] for r in self.fixture], [0, 0, 0, 0, 1, 1, 1, 1])

        splits = pipeline.build_splits(self.fixture, self.config)
        self.assertEqual([r["record_id"] for r in splits["train"]], ["r1", "r4", "r5", "r8"])
        self.assertEqual([r["record_id"] for r in splits["val"]], ["r2", "r6"])
        self.assertEqual([r["record_id"] for r in splits["test"]], ["r3", "r7"])

        # Each split has balanced class distribution and disjoint groups.
        train_groups = {r["group_id"] for r in splits["train"]}
        val_groups = {r["group_id"] for r in splits["val"]}
        test_groups = {r["group_id"] for r in splits["test"]}
        self.assertTrue(train_groups.isdisjoint(val_groups))
        self.assertTrue(train_groups.isdisjoint(test_groups))
        self.assertTrue(val_groups.isdisjoint(test_groups))

    def test_save_and_reload_reconstructs_identical_splits_and_predictions(self) -> None:
        expected_run = pipeline.run_pipeline(self.config, self.fixture)
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            pipeline.save_config(self.config, cfg_path, known_records=self.fixture)
            reloaded_cfg = pipeline.load_config(cfg_path, known_records=self.fixture)
            reloaded_run = pipeline.run_pipeline(reloaded_cfg, self.fixture)

        self.assertEqual(expected_run["split_ids"], reloaded_run["split_ids"])
        self.assertEqual(expected_run["tree"], reloaded_run["tree"])
        self.assertEqual(expected_run["split_predictions"], reloaded_run["split_predictions"])
        self.assertEqual(reloaded_run["split_predictions"]["val"], {"r2": 0, "r6": 1})
        self.assertEqual(reloaded_run["split_predictions"]["test"], {"r3": 0, "r7": 1})

    def test_rejects_unknown_and_contradictory_config_fields(self) -> None:
        unknown_field_cfg = json.loads(json.dumps(self.config))
        unknown_field_cfg["unexpected_flag"] = True
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.validate_config(unknown_field_cfg, known_records=self.fixture)

        contradictory_split_cfg = json.loads(json.dumps(self.config))
        contradictory_split_cfg["split_ids"]["val"].append("r1")
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.validate_config(contradictory_split_cfg, known_records=self.fixture)

        contradictory_algo_cfg = json.loads(json.dumps(self.config))
        contradictory_algo_cfg["algorithm_settings"]["min_samples_split"] = 2
        contradictory_algo_cfg["algorithm_settings"]["min_samples_leaf"] = 3
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.validate_config(contradictory_algo_cfg, known_records=self.fixture)

        bad_version_cfg = json.loads(json.dumps(self.config))
        bad_version_cfg["schema_version"] = "99.0.0"
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.validate_config(bad_version_cfg, known_records=self.fixture)

    def test_rejects_incompatible_input_shape(self) -> None:
        splits = pipeline.build_splits(self.fixture, self.config)
        model = pipeline.train_from_config(splits["train"], self.config)

        # Wrong feature vector length (3 instead of 2)
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.predict(model, [{"record_id": "bad1", "features": [1.0, 1.0, 9.0]}])

        # Missing required feature key
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.predict(model, [{"record_id": "bad2", "x1": 1.0}])

        # Non-numeric feature value (bool)
        with self.assertRaises(pipeline.ConfigurationError):
            pipeline.predict(model, [{"record_id": "bad3", "x1": True, "x2": 1.0}])


if __name__ == "__main__":
    unittest.main()
