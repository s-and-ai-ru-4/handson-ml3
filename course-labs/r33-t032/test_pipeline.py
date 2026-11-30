import copy
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestLeakageFreeSplitManifest(unittest.TestCase):
    def test_fixture_contract_matches_literal_values(self):
        rows = pipeline.load_fixture()
        self.assertEqual(len(rows), 8)
        self.assertEqual([int(r["x1"]) for r in rows], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1.0 for r in rows))
        self.assertEqual([r["label"] for r in rows], [0, 0, 0, 0, 1, 1, 1, 1])

    def test_manifest_is_deterministic_disjoint_and_stratified(self):
        rows = pipeline.load_fixture()
        m1 = pipeline.build_split_manifest(rows, seed=42)
        m2 = pipeline.build_split_manifest(rows, seed=42)

        self.assertEqual(m1["splits"], m2["splits"])
        self.assertEqual(m1["splits"]["train"]["record_ids"], ["r1", "r4", "r5", "r8"])
        self.assertEqual(m1["splits"]["val"]["record_ids"], ["r2", "r6"])
        self.assertEqual(m1["splits"]["test"]["record_ids"], ["r3", "r7"])

        self.assertEqual(m1["splits"]["train"]["label_counts"], {"0": 2, "1": 2})
        self.assertEqual(m1["splits"]["val"]["label_counts"], {"0": 1, "1": 1})
        self.assertEqual(m1["splits"]["test"]["label_counts"], {"0": 1, "1": 1})

        all_ids = (
            m1["splits"]["train"]["record_ids"]
            + m1["splits"]["val"]["record_ids"]
            + m1["splits"]["test"]["record_ids"]
        )
        self.assertEqual(len(all_ids), len(set(all_ids)))
        all_groups = (
            m1["splits"]["train"]["group_ids"]
            + m1["splits"]["val"]["group_ids"]
            + m1["splits"]["test"]["group_ids"]
        )
        self.assertEqual(len(all_groups), len(set(all_groups)))

    def test_overlapping_record_ids_and_groups_are_rejected(self):
        rows = pipeline.load_fixture()
        manifest = pipeline.build_split_manifest(rows)

        # Overlapping record ID across splits
        bad_rec_manifest = copy.deepcopy(manifest)
        bad_rec_manifest["splits"]["val"]["record_ids"].append("r1")
        with self.assertRaises(ValueError) as rec_ctx:
            pipeline.validate_split_manifest(bad_rec_manifest, rows)
        self.assertIn("Record leakage", str(rec_ctx.exception))

        # Overlapping group ID across splits
        with self.assertRaises(ValueError) as grp_ctx:
            pipeline.build_split_manifest(
                rows,
                split_groups={"train": ("g1", "g2"), "val": ("g2", "g3"), "test": ("g4",)},
            )
        self.assertIn("Group leakage", str(grp_ctx.exception))

        # Same group split across train and test via row perturbation
        leaked_rows = copy.deepcopy(rows)
        leaked_rows[2]["group_id"] = "g1"  # r3 shares group g1 with r1, r8
        bad_grp_manifest = copy.deepcopy(manifest)
        with self.assertRaises(ValueError) as cross_ctx:
            pipeline.validate_split_manifest(bad_grp_manifest, leaked_rows)
        self.assertIn("Group", str(cross_ctx.exception))

    def test_chronological_time_series_split_and_future_leakage_rejection(self):
        rows = pipeline.load_fixture()
        timed_rows = []
        for idx, row in enumerate(rows):
            r = dict(row)
            r["group_id"] = f"tg_{idx}"
            r["timestamp"] = 100 + idx
            timed_rows.append(r)

        chrono = pipeline.make_chronological_manifest(timed_rows, train_end=103, val_end=105)
        self.assertEqual(chrono["splits"]["train"]["timestamps"], [100, 101, 102, 103])
        self.assertEqual(chrono["splits"]["val"]["timestamps"], [104, 105])
        self.assertEqual(chrono["splits"]["test"]["timestamps"], [106, 107])

        # Deliberately swap a future timestamp into train -> must be rejected
        bad_chrono = copy.deepcopy(chrono)
        bad_chrono["splits"]["train"]["record_ids"] = ["r1", "r2", "r3", "r7"]
        bad_chrono["splits"]["train"]["group_ids"] = ["tg_0", "tg_1", "tg_2", "tg_6"]
        bad_chrono["splits"]["test"]["record_ids"] = ["r4", "r8"]
        bad_chrono["splits"]["test"]["group_ids"] = ["tg_3", "tg_7"]
        with self.assertRaises(ValueError) as ctx:
            pipeline.validate_split_manifest(bad_chrono, timed_rows, enforce_chronological=True)
        self.assertIn("Chronological leakage", str(ctx.exception))

    def test_making_predictions_on_disjoint_splits(self):
        out = pipeline.run_pipeline(seed=42)
        self.assertTrue(out["is_synthetic_smoke_fixture"])
        self.assertEqual(out["model"]["threshold"], 3.5)
        self.assertEqual([p["predicted_label"] for p in out["val_predictions"]], [0, 1])
        self.assertEqual([p["predicted_label"] for p in out["test_predictions"]], [0, 1])
        self.assertEqual(out["test_predictions"][0]["probabilities"], [1.0, 0.0])
        self.assertEqual(out["test_predictions"][1]["probabilities"], [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
