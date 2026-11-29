import copy
import sys
import tempfile
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestSavedImagePipelineInterface(unittest.TestCase):
    def test_fixture_six_4x4_images_and_splits(self):
        records = pipeline.load_fixture()
        self.assertEqual(len(records), 6)
        self.assertEqual([r["record_id"] for r in records], [f"img_{i}" for i in range(1, 7)])
        self.assertEqual([r["label"] for r in records], [0, 0, 0, 1, 1, 1])

        for rec in records[:3]:
            self.assertEqual(rec["pixels"], [[0] * 4 for _ in range(4)])
        for rec in records[3:]:
            for r in range(4):
                for c in range(4):
                    expected = 255 if r == c else 0
                    self.assertEqual(rec["pixels"][r][c], expected)

        splits = pipeline.split_fixture(records)
        self.assertEqual([r["record_id"] for r in splits["train"]], ["img_1", "img_4"])
        self.assertEqual([r["record_id"] for r in splits["val"]], ["img_2", "img_5"])
        self.assertEqual([r["record_id"] for r in splits["test"]], ["img_3", "img_6"])

    def test_save_reload_equivalence_without_training_data(self):
        records = pipeline.load_fixture()
        splits = pipeline.split_fixture(records)
        artifact = pipeline.fit_pipeline(splits["train"], seed=42)

        inference_only = [
            {"record_id": r["record_id"], "pixels": r["pixels"]}
            for r in splits["test"]
        ]
        preds_before = pipeline.predict(artifact, inference_only)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_path = Path(tmpdir) / "pipeline_artifact.json"
            pipeline.save_pipeline(artifact, saved_path)
            # Delete in-memory training reference and reload strictly from JSON
            reloaded = pipeline.load_pipeline(saved_path)
            preds_after = pipeline.predict(reloaded, inference_only)

        self.assertTrue(
            pipeline.predictions_agree(preds_before, preds_after, tol=pipeline.TOLERANCE)
        )
        self.assertEqual(preds_after[0]["record_id"], "img_3")
        self.assertEqual(preds_after[0]["predicted_label"], 0)
        self.assertAlmostEqual(preds_after[0]["class_prob"], 0.017986, places=6)
        self.assertEqual(preds_after[1]["record_id"], "img_6")
        self.assertEqual(preds_after[1]["predicted_label"], 1)
        self.assertAlmostEqual(preds_after[1]["class_prob"], 0.982014, places=6)
        self.assertEqual(preds_after[1]["bbox"], [0.0, 0.0, 0.982014, 0.982014])

    def test_rejects_version_schema_mismatches_and_pickles(self):
        records = pipeline.load_fixture()
        splits = pipeline.split_fixture(records)
        artifact = pipeline.fit_pipeline(splits["train"], seed=42)

        bad_version = copy.deepcopy(artifact)
        bad_version["artifact_version"] = "9.9"
        with self.assertRaises(ValueError):
            pipeline.validate_artifact(bad_version)

        missing_param = copy.deepcopy(artifact)
        del missing_param["parameters"]["cls_weight"]
        with self.assertRaises(ValueError):
            pipeline.validate_artifact(missing_param)

        with tempfile.TemporaryDirectory() as tmpdir:
            pkl_path = Path(tmpdir) / "unsafe.pkl"
            with self.assertRaises(ValueError):
                pipeline.save_pipeline(artifact, pkl_path)

            disguised_json = Path(tmpdir) / "disguised.json"
            disguised_json.write_bytes(b"\x80\x04\x95\x05\x00\x00\x00")
            with self.assertRaises(ValueError):
                pipeline.load_pipeline(disguised_json)

    def test_rejects_malformed_inference_images(self):
        records = pipeline.load_fixture()
        splits = pipeline.split_fixture(records)
        artifact = pipeline.fit_pipeline(splits["train"], seed=42)

        with self.assertRaises(ValueError):
            pipeline.predict(artifact, [{"record_id": "bad_3x4", "pixels": [[0] * 4] * 3}])

        over_range = [[0] * 4 for _ in range(4)]
        over_range[0][0] = 256
        with self.assertRaises(ValueError):
            pipeline.predict(artifact, [{"record_id": "bad_px", "pixels": over_range}])

        with self.assertRaises(ValueError):
            pipeline.predict(artifact, [{"record_id": "no_pixels"}])


if __name__ == "__main__":
    unittest.main()
