import copy
import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestTfDataSchemaContract(unittest.TestCase):
    def test_valid_fixture_passes_and_matches_literal_contract(self):
        payload = pipeline.load_fixture()
        self.assertTrue(payload["is_synthetic_smoke_fixture"])
        records = payload["records"]
        self.assertEqual(len(records), 6)

        zeros_expected = [[0, 0, 0, 0] for _ in range(4)]
        diag_expected = [
            [255, 0, 0, 0],
            [0, 255, 0, 0],
            [0, 0, 255, 0],
            [0, 0, 0, 255],
        ]
        label0 = [r for r in records if r["label"] == 0]
        label1 = [r for r in records if r["label"] == 1]
        self.assertEqual(len(label0), 3)
        self.assertEqual(len(label1), 3)
        self.assertTrue(all(r["pixels"] == zeros_expected for r in label0))
        self.assertTrue(all(r["pixels"] == diag_expected for r in label1))

        report = pipeline.validate_records(records)
        self.assertTrue(report["valid"])
        self.assertEqual(report["total_records"], 6)
        self.assertEqual(report["passed_count"], 6)
        self.assertEqual(report["failed_count"], 0)
        self.assertEqual(report["errors"], [])

    def test_missing_id_fails_with_specific_reason_without_dropping_records(self):
        records = copy.deepcopy(pipeline.load_fixture()["records"])
        records[1]["record_id"] = ""
        del records[4]["record_id"]

        report = pipeline.validate_records(records)
        self.assertFalse(report["valid"])
        self.assertEqual(report["total_records"], 6)
        self.assertEqual(report["failed_count"], 2)

        fields = [(e["record_index"], e["record_id"], e["field"]) for e in report["errors"]]
        self.assertIn((1, None, "record_id"), fields)
        self.assertIn((4, None, "record_id"), fields)
        self.assertIn("empty text", report["errors"][0]["reason"])
        self.assertIn("missing record_id", report["errors"][1]["reason"])

        with self.assertRaises(ValueError) as ctx:
            pipeline.assert_valid_records(records)
        self.assertIn("field=record_id", str(ctx.exception))

    def test_duplicate_record_id_fails_with_specific_reason(self):
        records = copy.deepcopy(pipeline.load_fixture()["records"])
        records[3]["record_id"] = "img_01"

        report = pipeline.validate_records(records)
        self.assertFalse(report["valid"])
        self.assertEqual(report["total_records"], 6)
        self.assertEqual(len(report["errors"]), 1)
        err = report["errors"][0]
        self.assertEqual(err["record_id"], "img_01")
        self.assertEqual(err["field"], "record_id")
        self.assertIn("duplicate record_id", err["reason"])

    def test_malformed_numeric_text_and_tensor_data_reported_without_dropping(self):
        records = copy.deepcopy(pipeline.load_fixture()["records"])
        records[0]["label"] = "1"              # malformed numeric label
        records[1]["group_id"] = "   "          # malformed empty text
        records[2]["pixels"] = [[0, 0], [0, 0]] # malformed tensor shape (2x2)
        records[3]["pixels"][1][1] = "255"      # malformed numeric inside tensor
        records[4]["pixels"][0][0] = 300        # out-of-range pixel
        records[5]["label"] = True              # bool is not valid int label

        report = pipeline.validate_records(records)
        self.assertFalse(report["valid"])
        self.assertEqual(report["total_records"], 6)
        self.assertEqual(report["passed_count"], 0)
        self.assertEqual(report["failed_count"], 6)
        self.assertEqual(len(report["errors"]), 6)

        by_id = {err["record_id"]: err for err in report["errors"]}
        self.assertEqual(by_id["img_01"]["field"], "label")
        self.assertIn("malformed numeric label", by_id["img_01"]["reason"])
        self.assertEqual(by_id["img_02"]["field"], "group_id")
        self.assertIn("empty text", by_id["img_02"]["reason"])
        self.assertEqual(by_id["img_03"]["field"], "pixels")
        self.assertIn("malformed tensor shape", by_id["img_03"]["reason"])
        self.assertEqual(by_id["img_04"]["field"], "pixels")
        self.assertIn("malformed numeric pixel", by_id["img_04"]["reason"])
        self.assertEqual(by_id["img_05"]["field"], "pixels")
        self.assertIn("out-of-range pixel", by_id["img_05"]["reason"])
        self.assertEqual(by_id["img_06"]["field"], "label")
        self.assertIn("malformed numeric label", by_id["img_06"]["reason"])

    def test_explicit_group_disjoint_train_val_test_splits_and_seeded_batching(self):
        summary = pipeline.run_pipeline(seed=42)
        self.assertTrue(summary["is_synthetic_smoke_fixture"])
        splits = summary["split_record_ids"]
        groups = summary["split_group_ids"]

        self.assertEqual(splits["train"], ["img_01", "img_04"])
        self.assertEqual(splits["val"], ["img_02", "img_05"])
        self.assertEqual(splits["test"], ["img_03", "img_06"])

        all_ids = splits["train"] + splits["val"] + splits["test"]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        all_groups = groups["train"] + groups["val"] + groups["test"]
        self.assertEqual(len(all_groups), len(set(all_groups)))
        self.assertEqual(summary["train_batch_sizes"], [2])


if __name__ == "__main__":
    unittest.main()
