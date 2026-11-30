"""Unit tests for R33-T045 float32 image preprocessing contract."""

import copy
import random
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import IS_SYNTHETIC, RECORDS, SCHEMA, SPLIT_GROUPS
from pipeline import (
    ImagePreprocessingContract,
    run_preprocessing_pipeline,
    split_records_by_group,
    validate_and_preprocess_image,
)


class TestR33T045(unittest.TestCase):
    """Offline, CPU-only bounded verification tests for R33-T045."""

    def test_synthetic_fixture_schema_and_values(self):
        self.assertTrue(IS_SYNTHETIC)
        self.assertEqual(SCHEMA, ("record_id", "group_id", "pixels", "label"))
        self.assertEqual(len(RECORDS), 6)
        self.assertEqual(len({r["record_id"] for r in RECORDS}), 6)
        self.assertTrue(all(isinstance(r["group_id"], str) and r["group_id"] for r in RECORDS))

        zeros = [r for r in RECORDS if r["label"] == 0]
        diagonals = [r for r in RECORDS if r["label"] == 1]
        self.assertEqual(len(zeros), 3)
        self.assertEqual(len(diagonals), 3)
        for rec in zeros:
            self.assertEqual(rec["pixels"], [[0] * 4 for _ in range(4)])
        expected_diag = [[255 if i == j else 0 for j in range(4)] for i in range(4)]
        for rec in diagonals:
            self.assertEqual(rec["pixels"], expected_diag)

    def test_output_values_dtype_and_explicit_channel_shape(self):
        random.seed(42)
        splits = split_records_by_group(RECORDS, SPLIT_GROUPS)
        contract = ImagePreprocessingContract()
        train_batch = contract.fit_transform(splits["train"])
        val_batch = contract.transform(splits["validation"])
        test_batch = contract.transform(splits["test"])

        for batch, expected_ids in (
            (train_batch, ("img_1", "img_4")),
            (val_batch, ("img_2", "img_5")),
            (test_batch, ("img_3", "img_6")),
        ):
            self.assertEqual(batch.dtype, "float32")
            self.assertEqual(batch.shape, (2, 4, 4, 1))
            self.assertEqual(batch.record_ids, expected_ids)
            self.assertEqual(len(batch.raw_bytes), 2 * 4 * 4 * 1 * 4)

            # First record in each split is all-zero -> 0.0; second has white diagonal -> 1.0.
            zero_tensor = [[[(0.0,) for _ in range(4)] for _ in range(4)]]
            diag_tensor = tuple(
                tuple((1.0,) if i == j else (0.0,) for j in range(4))
                for i in range(4)
            )
            self.assertEqual(batch.data[0], tuple(tuple(row) for row in zero_tensor[0]))
            self.assertEqual(batch.data[1], diag_tensor)

        # Verify exact IEEE-754 float32 quantization for intermediate pixel values.
        probe = {
            "record_id": "probe",
            "group_id": "g_probe",
            "pixels": [[128, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            "label": 0,
        }
        _, _, _, tensor_hwc, _ = validate_and_preprocess_image(probe)
        expected_f32 = struct.unpack("!f", struct.pack("!f", 128.0 / 255.0))[0]
        self.assertEqual(tensor_hwc[0][0][0], expected_f32)

    def test_fitting_on_held_out_is_impossible_and_contamination_rejected(self):
        splits = split_records_by_group(RECORDS, SPLIT_GROUPS)
        contract = ImagePreprocessingContract()

        with self.assertRaises(RuntimeError):
            contract.transform(splits["test"])

        contract.fit(splits["train"])
        before_ids = contract.train_record_ids
        before_groups = contract.train_group_ids
        before_range = contract.train_pixel_range

        # transform accepts only held-out data; fitting kwargs or property mutation fail.
        with self.assertRaises(TypeError):
            contract.transform(splits["test"], fit=True)
        with self.assertRaises(AttributeError):
            contract.train_group_ids = frozenset({"hacked"})

        contract.transform(splits["validation"])
        contract.transform(splits["test"])
        self.assertEqual(contract.train_record_ids, before_ids)
        self.assertEqual(contract.train_group_ids, before_groups)
        self.assertEqual(contract.train_pixel_range, before_range)

        # Deliberate contamination: held-out batch reusing training record_id or group_id.
        contaminated_by_id = [dict(splits["test"][0], record_id="img_1")]
        with self.assertRaises(ValueError):
            contract.transform(contaminated_by_id)

        contaminated_by_group = [dict(splits["test"][0], group_id="g_train")]
        with self.assertRaises(ValueError):
            contract.transform(contaminated_by_group)

        leaked_split_map = {
            "train": ["g_train"],
            "validation": ["g_val", "g_train"],
            "test": ["g_test"],
        }
        with self.assertRaises(ValueError):
            run_preprocessing_pipeline(RECORDS, leaked_split_map)

    def test_invalid_dimensions_and_out_of_range_pixels_rejected(self):
        bad_dims = [
            [[0] * 4 for _ in range(3)],          # 3x4 instead of 4x4
            [[0] * 3 for _ in range(4)],          # 4x3 instead of 4x4
            [[[0, 0, 0]] * 4 for _ in range(4)],  # 4x4x3 unexpected channels
            [0] * 16,                             # flat 1D instead of 4x4
        ]
        for bad_pixels in bad_dims:
            with self.subTest(bad_pixels=bad_pixels):
                rec = copy.deepcopy(RECORDS[0])
                rec["pixels"] = bad_pixels
                with self.assertRaises(ValueError):
                    validate_and_preprocess_image(rec)

        bad_values = [-1, 256, float("nan"), float("inf"), True, "255"]
        for bad_val in bad_values:
            with self.subTest(bad_val=bad_val):
                rec = copy.deepcopy(RECORDS[0])
                rec["pixels"][1][2] = bad_val
                with self.assertRaises(ValueError):
                    validate_and_preprocess_image(rec)


if __name__ == "__main__":
    unittest.main()
