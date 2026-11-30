"""Unit tests for R33-T047 saved-pipeline interface."""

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


class SavedModelInterfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = pipeline.load_fixture()
        self.splits = pipeline.build_splits(self.fixture)
        self.bundle = pipeline.train_saved_bundle(self.splits["train"], seed=pipeline.SEED)

    def test_fixture_contract_and_disjoint_splits(self) -> None:
        records = self.fixture["records"]
        self.assertEqual(len(records), 6)
        zeros = [r for r in records if r["label"] == 0]
        diags = [r for r in records if r["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(diags), 3)

        self.assertEqual([r["record_id"] for r in self.splits["train"]], ["img_01", "img_04"])
        self.assertEqual([r["record_id"] for r in self.splits["val"]], ["img_02", "img_05"])
        self.assertEqual([r["record_id"] for r in self.splits["test"]], ["img_03", "img_06"])

    def test_save_and_reload_json_bundle_preserves_predictions_within_tolerance(self) -> None:
        # Strip training labels/groups completely for inference inputs.
        test_inputs = [{"record_id": r["record_id"], "pixels": r["pixels"]} for r in self.splits["test"]]
        before = pipeline.predict_records(self.bundle, test_inputs)

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = Path(tmpdir) / "model_bundle.json"
            pipeline.save_model_bundle(self.bundle, bundle_path)
            reloaded_bundle = pipeline.load_model_bundle(bundle_path)
            after = pipeline.predict_records(reloaded_bundle, test_inputs)

        self.assertEqual([r["predicted_label"] for r in after], [0, 1])
        for b_item, a_item in zip(before, after):
            self.assertEqual(b_item["record_id"], a_item["record_id"])
            self.assertEqual(b_item["predicted_label"], a_item["predicted_label"])
            self.assertLessEqual(
                abs(b_item["probability"] - a_item["probability"]),
                pipeline.PREDICTION_TOLERANCE,
            )

    def test_rejects_schema_and_version_mismatches_and_pickle_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_ver = dict(self.bundle)
            bad_ver["schema_version"] = "2.0.0"
            bad_path = Path(tmpdir) / "bad_version.json"
            bad_path.write_text(json.dumps(bad_ver), encoding="utf-8")
            with self.assertRaises(pipeline.ModelInterfaceError):
                pipeline.load_model_bundle(bad_path)

            unknown_field = dict(self.bundle)
            unknown_field["unexpected"] = "nope"
            with self.assertRaises(pipeline.ModelInterfaceError):
                pipeline.validate_bundle(unknown_field)

            pkl_path = Path(tmpdir) / "untrusted.pkl"
            pkl_path.write_bytes(b"\x80\x04\x95\x00")
            with self.assertRaises(pipeline.ModelInterfaceError):
                pipeline.load_model_bundle(pkl_path)

    def test_rejects_invalid_inference_inputs(self) -> None:
        # Wrong pixel dimensions (4x3)
        with self.assertRaises(pipeline.ModelInterfaceError):
            pipeline.predict_records(
                self.bundle,
                [{"record_id": "bad_shape", "pixels": [[0, 0, 0]] * 4}],
            )

        # Out-of-range pixel value (> 255)
        with self.assertRaises(pipeline.ModelInterfaceError):
            pipeline.predict_records(
                self.bundle,
                [{"record_id": "bad_val", "pixels": [[300, 0, 0, 0]] + [[0, 0, 0, 0]] * 3}],
            )

        # Boolean value disguised as int
        with self.assertRaises(pipeline.ModelInterfaceError):
            pipeline.predict_records(
                self.bundle,
                [{"record_id": "bad_bool", "pixels": [[True, 0, 0, 0]] + [[0, 0, 0, 0]] * 3}],
            )


if __name__ == "__main__":
    unittest.main()
