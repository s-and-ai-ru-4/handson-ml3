import copy
import sys
import tempfile
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestSequenceConfigReproducibility(unittest.TestCase):
    def test_fixture_values_and_chronological_splits(self):
        rows = pipeline.load_fixture()
        self.assertEqual(len(rows), 10)
        self.assertEqual([r["record_id"] for r in rows], [f"d{i}" for i in range(1, 11)])
        self.assertEqual(
            [int(r["value"]) for r in rows],
            [10, 12, 11, 13, 15, 14, 16, 18, 17, 19],
        )

        cfg = pipeline.load_config(fixture_rows=rows)
        self.assertEqual(cfg["split_ids"]["train"], ["d1", "d2", "d3", "d4", "d5", "d6"])
        self.assertEqual(cfg["split_ids"]["val"], ["d7", "d8"])
        self.assertEqual(cfg["split_ids"]["test"], ["d9", "d10"])
        self.assertFalse(cfg["algorithm_settings"]["shuffle"])

    def test_save_and_reload_reconstructs_splits_and_predictions(self):
        base_cfg = pipeline.build_default_config(seed=42)
        first_run = pipeline.run_configured_pipeline(cfg=base_cfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_file = Path(tmpdir) / "saved_config.json"
            saved = pipeline.save_config(base_cfg, cfg_file)
            self.assertTrue(saved["environment"]["python_version"])

            reloaded = pipeline.load_config(cfg_file)
            second_run = pipeline.run_configured_pipeline(cfg=reloaded)

        self.assertEqual(first_run["splits"], second_run["splits"])
        self.assertEqual(first_run["splits"]["val"]["predicted"], [14.359941, 14.828035])
        self.assertEqual(first_run["splits"]["test"]["predicted"], [15.259939, 15.201499])
        self.assertEqual(first_run["data_source"], "synthetic_daily_fixture_only")

    def test_rejects_unknown_fields_and_contradictory_settings(self):
        rows = pipeline.load_fixture()
        cfg = pipeline.build_default_config(seed=42)

        unknown_top = copy.deepcopy(cfg)
        unknown_top["extra_knob"] = 123
        with self.assertRaises(ValueError):
            pipeline.validate_config(unknown_top)

        unknown_algo = copy.deepcopy(cfg)
        unknown_algo["algorithm_settings"]["dropout_rate"] = 0.2
        with self.assertRaises(ValueError):
            pipeline.validate_config(unknown_algo)

        shuffled = copy.deepcopy(cfg)
        shuffled["algorithm_settings"]["shuffle"] = True
        with self.assertRaises(ValueError):
            pipeline.validate_config(shuffled)

        wrong_order_len = copy.deepcopy(cfg)
        wrong_order_len["feature_ordering"] = ["lag_1"]
        with self.assertRaises(ValueError):
            pipeline.validate_config(wrong_order_len)

        reordered_splits = copy.deepcopy(cfg)
        reordered_splits["split_ids"]["val"] = ["d8", "d7"]
        with self.assertRaises(ValueError):
            pipeline.validate_config(reordered_splits, fixture_rows=rows)

    def test_rejects_incompatible_input_shapes(self):
        rows = pipeline.load_fixture()
        cfg = pipeline.build_default_config(seed=42)
        params = pipeline.fit_sequence_model(rows[:6], cfg)

        with self.assertRaises(ValueError):
            pipeline.predict_windows(params, [[10.0, 12.0, 11.0]])

        with self.assertRaises(ValueError):
            pipeline.predict_windows(params, [10.0, 12.0])

        with self.assertRaises(ValueError):
            pipeline.predict_windows(params, [])


if __name__ == "__main__":
    unittest.main()
