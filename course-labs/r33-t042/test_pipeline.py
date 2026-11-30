
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import RECORDS, nearest_centroid
from pipeline import create_split_manifest, validate_manifest, write_split_manifest


class TestR33T042(unittest.TestCase):

    # 1. Nearest centroid tests

    def test_nearest_centroid_assignments(self):
        assignments = [
            nearest_centroid(record) for record in RECORDS
        ]
        self.assertEqual(assignments, [0, 0, 0, 1, 1, 1])

    def test_corrupted_centroid_expected_results(self):
        actual = [
            nearest_centroid(record) for record in RECORDS
        ]
        corrupted_expected = [0, 0, 1, 1, 1, 1]

        self.assertNotEqual(actual, corrupted_expected)

    # 2. Split manifest tests

    def test_split_manifest_is_deterministic(self):
        first = create_split_manifest(RECORDS, seed=42)
        second = create_split_manifest(RECORDS, seed=42)
        self.assertEqual(first, second)

    def test_all_records_are_present(self):
        manifest = create_split_manifest(RECORDS)

        actual_ids = {
            rid
            for split in manifest.values()
            for rid in split
        }

        expected_ids = {r["record_id"] for r in RECORDS}
        self.assertEqual(actual_ids, expected_ids)

    def test_splits_are_disjoint(self):
        manifest = create_split_manifest(RECORDS)

        train = set(manifest["train"])
        validation = set(manifest["validation"])
        test = set(manifest["test"])

        self.assertTrue(train.isdisjoint(validation))
        self.assertTrue(train.isdisjoint(test))
        self.assertTrue(validation.isdisjoint(test))

    # 3. Invalid input tests

    def test_duplicate_record_ids_are_rejected(self):
        with self.assertRaises(ValueError):
            create_split_manifest(RECORDS + [RECORDS[0]])

    def test_invalid_ratios_are_rejected(self):
        invalid_ratios = [
            (0, 0.25),
            (-0.1, 0.25),
            (1.1, 0.25),
            (0.5, 0),
            (0.5, -0.1),
            (0.5, 1.1),
            (0.5, 0.5),
            (float("nan"), 0.25),
            (0.5, float("inf")),
            (True, 0.25),
            ("0.5", 0.25),
        ]

        for train, validation in invalid_ratios:
            with self.subTest(train=train, validation=validation):
                with self.assertRaises(ValueError):
                    create_split_manifest(
                        RECORDS,
                        train_ratio=train,
                        validation_ratio=validation,
                    )

    def test_empty_records_are_rejected(self):
        with self.assertRaises(ValueError):
            create_split_manifest([])

    def test_missing_timestamp_is_rejected(self):
        records = [
            {"record_id": "A", "timestamp": 1},
            {"record_id": "B"},
            {"record_id": "C", "timestamp": 3},
        ]

        with self.assertRaises(ValueError):
            create_split_manifest(records)

    def test_none_timestamp_is_rejected(self):
        records = [
            {"record_id": "A", "timestamp": 1},
            {"record_id": "B", "timestamp": None},
        ]

        with self.assertRaises(ValueError):
            create_split_manifest(records)

    # 4. Leakage tests

    def test_group_leakage_is_rejected(self):
        records = [
            {"record_id": "A", "group_id": "G1"},
            {"record_id": "B", "group_id": "G1"},
            {"record_id": "C", "group_id": "G2"},
        ]

        bad_manifest = {
            "train": ["A"],
            "validation": ["B"],
            "test": ["C"],
        }

        with self.assertRaises(ValueError):
            validate_manifest(records, bad_manifest)

    def test_user_leakage_is_rejected(self):
        records = [
            {"record_id": "A", "user_id": "U1"},
            {"record_id": "B", "user_id": "U1"},
            {"record_id": "C", "user_id": "U2"},
        ]

        bad_manifest = {
            "train": ["A"],
            "validation": ["B"],
            "test": ["C"],
        }

        with self.assertRaises(ValueError):
            validate_manifest(records, bad_manifest)

    def test_group_and_user_are_kept_together(self):
        records = [
            {"record_id": "A", "group_id": "G1"},
            {"record_id": "B", "group_id": "G1", "user_id": "U1"},
            {"record_id": "C", "user_id": "U1"},
            {"record_id": "D"},
            {"record_id": "E"},
            {"record_id": "F"},
        ]

        manifest = create_split_manifest(records, seed=42)

        owner = {}

        for split, ids in manifest.items():
            for rid in ids:
                owner[rid] = split

        self.assertEqual(owner["A"], owner["B"])
        self.assertEqual(owner["B"], owner["C"])

    def test_corrupted_manifest_is_rejected(self):
        manifest = create_split_manifest(RECORDS)

        manifest["train"].append("UNKNOWN")

        with self.assertRaises(ValueError):
            validate_manifest(RECORDS, manifest)

    # 5. Time-series tests

    def test_time_series_is_chronological(self):
        records = [
            {"record_id": "T1", "timestamp": 1},
            {"record_id": "T2", "timestamp": 2},
            {"record_id": "T3", "timestamp": 3},
            {"record_id": "T4", "timestamp": 4},
            {"record_id": "T5", "timestamp": 5},
            {"record_id": "T6", "timestamp": 6},
        ]

        manifest = create_split_manifest(records)

        timestamps = {
            r["record_id"]: r["timestamp"]
            for r in records
        }

        train_max = max(
            timestamps[r] for r in manifest["train"]
        )
        validation_min = min(
            timestamps[r] for r in manifest["validation"]
        )
        validation_max = max(
            timestamps[r] for r in manifest["validation"]
        )
        test_min = min(
            timestamps[r] for r in manifest["test"]
        )

        self.assertLess(train_max, validation_min)
        self.assertLess(validation_max, test_min)

    def test_overlapping_group_time_ranges_are_rejected(self):
        records = [
            {"record_id": "A", "group_id": "G1", "timestamp": 1},
            {"record_id": "B", "group_id": "G1", "timestamp": 4},
            {"record_id": "C", "group_id": "G2", "timestamp": 3},
            {"record_id": "D", "group_id": "G2", "timestamp": 5},
        ]

        with self.assertRaises(ValueError):
            create_split_manifest(records)

    def test_touching_group_time_ranges_are_rejected(self):
        records = [
            {"record_id": "A", "group_id": "G1", "timestamp": 1},
            {"record_id": "B", "group_id": "G1", "timestamp": 3},
            {"record_id": "C", "group_id": "G2", "timestamp": 3},
            {"record_id": "D", "group_id": "G2", "timestamp": 4},
        ]

        with self.assertRaises(ValueError):
            create_split_manifest(records)

    def test_unsorted_input_is_sorted_chronologically(self):
        records = [
            {"record_id": "C", "timestamp": 3},
            {"record_id": "A", "timestamp": 1},
            {"record_id": "B", "timestamp": 2},
            {"record_id": "F", "timestamp": 6},
            {"record_id": "D", "timestamp": 4},
            {"record_id": "E", "timestamp": 5},
        ]

        manifest = create_split_manifest(records)

        timestamps = {
            r["record_id"]: r["timestamp"]
            for r in records
        }

        for split in ("train", "validation", "test"):
            values = [
                timestamps[rid] for rid in manifest[split]
            ]
            self.assertEqual(values, sorted(values))

    def test_empty_and_none_record_id_are_rejected(self):
        for bad_id in (None, "", "   "):
            with self.subTest(bad_id=bad_id):
                with self.assertRaises(ValueError):
                    create_split_manifest([{"record_id": bad_id, "x1": 0, "x2": 0}])

    def test_overlapping_record_ids_in_manifest_are_rejected(self):
        overlapping_manifest = {
            "train": ["P1", "P2", "P3"],
            "validation": ["P1", "P4"],
            "test": ["P5", "P6"],
        }
        with self.assertRaises(ValueError):
            validate_manifest(RECORDS, overlapping_manifest)

    def test_non_chronological_manifest_is_rejected(self):
        records = [
            {"record_id": "T1", "timestamp": 1},
            {"record_id": "T2", "timestamp": 2},
            {"record_id": "T3", "timestamp": 3},
            {"record_id": "T4", "timestamp": 4},
        ]
        bad_manifest = {
            "train": ["T1", "T4"],
            "validation": ["T2"],
            "test": ["T3"],
        }
        with self.assertRaises(ValueError):
            validate_manifest(records, bad_manifest)

    def test_write_split_manifest_writes_exact_record_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "manifest.json"
            expected = write_split_manifest(RECORDS, out_file, seed=42)
            loaded = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(loaded, expected)
            validate_manifest(RECORDS, loaded)


if __name__ == "__main__":
    unittest.main()
