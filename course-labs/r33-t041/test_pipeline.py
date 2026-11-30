"""Unit tests for R33-T041 time-series schema validator and split contract."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import IS_SYNTHETIC, RECORDS, SCHEMA
from pipeline import (
    ContractValidationError,
    split_time_series,
    summarize_splits,
    validate_time_series_records,
)


class TestR33T041(unittest.TestCase):
    """Offline, CPU-only bounded verification tests for R33-T041."""

    def test_valid_fixture_passes_and_is_explicitly_synthetic(self):
        self.assertTrue(IS_SYNTHETIC)
        self.assertEqual(SCHEMA, ("record_id", "timestamp", "value"))

        report = validate_time_series_records(RECORDS)
        self.assertTrue(report.is_valid)
        self.assertEqual(report.total_records, 10)
        self.assertEqual(report.valid_count, 10)
        self.assertEqual(report.failed_count, 0)
        self.assertEqual(report.failures, ())

        self.assertEqual([r["record_id"] for r in RECORDS], [f"d{i}" for i in range(1, 11)])
        self.assertEqual(
            [r["value"] for r in RECORDS],
            [10, 12, 11, 13, 15, 14, 16, 18, 17, 19],
        )

    def test_chronological_splits_no_shuffling(self):
        random.seed(42)
        splits = split_time_series(RECORDS)
        summary = summarize_splits(splits)

        self.assertEqual(summary["train"]["record_ids"], ["d1", "d2", "d3", "d4", "d5", "d6"])
        self.assertEqual(summary["train"]["values"], [10, 12, 11, 13, 15, 14])
        self.assertEqual(summary["validation"]["record_ids"], ["d7", "d8"])
        self.assertEqual(summary["validation"]["values"], [16, 18])
        self.assertEqual(summary["test"]["record_ids"], ["d9", "d10"])
        self.assertEqual(summary["test"]["values"], [17, 19])

        train_ids = set(summary["train"]["record_ids"])
        val_ids = set(summary["validation"]["record_ids"])
        test_ids = set(summary["test"]["record_ids"])
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))

        self.assertLess(max(summary["train"]["timestamps"]), min(summary["validation"]["timestamps"]))
        self.assertLess(max(summary["validation"]["timestamps"]), min(summary["test"]["timestamps"]))

    def test_shuffling_is_explicitly_rejected(self):
        with self.assertRaises(ValueError):
            split_time_series(RECORDS, shuffle=True)

    def test_missing_and_empty_record_id_fail_with_specific_reason(self):
        bad_records = [
            {"timestamp": "2026-01-01", "value": 10},
            {"record_id": "  ", "timestamp": "2026-01-02", "value": 12},
        ]
        report = validate_time_series_records(bad_records)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.failed_count, 2)
        self.assertEqual(report.failures[0].field, "record_id")
        self.assertIn("missing record_id", report.failures[0].reason)
        self.assertEqual(report.failures[1].field, "record_id")
        self.assertIn("non-empty string", report.failures[1].reason)

    def test_duplicate_record_id_fails_with_specific_reason(self):
        bad_records = [dict(r) for r in RECORDS]
        bad_records[4]["record_id"] = "d2"

        report = validate_time_series_records(bad_records)
        self.assertFalse(report.is_valid)
        self.assertEqual(len(report.failures), 1)
        failure = report.failures[0]
        self.assertEqual(failure.record_id, "d2")
        self.assertEqual(failure.field, "record_id")
        self.assertIn("duplicate record_id", failure.reason)

        with self.assertRaises(ContractValidationError):
            split_time_series(bad_records)

    def test_malformed_numeric_text_and_tensor_values_fail(self):
        bad_records = [
            {"record_id": "d1", "timestamp": "2026-01-01", "value": "not-a-number"},
            {"record_id": "d2", "timestamp": "2026-01-02", "value": [12, 13]},
            {"record_id": "d3", "timestamp": "2026-01-03", "value": float("nan")},
            {"record_id": "d4", "timestamp": "2026-01-04", "value": True},
        ]
        report = validate_time_series_records(bad_records)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.total_records, 4)
        self.assertEqual(report.valid_count, 0)
        self.assertEqual(report.failed_count, 4)
        self.assertEqual([f.record_id for f in report.failures], ["d1", "d2", "d3", "d4"])
        self.assertTrue(all(f.field == "value" for f in report.failures))
        self.assertIn("text", report.failures[0].reason)
        self.assertIn("tensor", report.failures[1].reason)
        self.assertIn("non-finite", report.failures[2].reason)
        self.assertIn("bool", report.failures[3].reason)

    def test_malformed_and_out_of_order_timestamps_fail(self):
        bad_records = [
            {"record_id": "d1", "timestamp": "bad-date", "value": 10},
            {"record_id": "d2", "timestamp": "2026-02-30", "value": 12},
            {"record_id": "d3", "timestamp": "2026-01-05", "value": 11},
            {"record_id": "d4", "timestamp": "2026-01-04", "value": 13},
        ]
        report = validate_time_series_records(bad_records)
        self.assertFalse(report.is_valid)
        self.assertEqual([f.record_id for f in report.failures], ["d1", "d2", "d4"])
        self.assertTrue(all(f.field == "timestamp" for f in report.failures))
        self.assertIn("malformed timestamp", report.failures[0].reason)
        self.assertIn("invalid calendar timestamp", report.failures[1].reason)
        self.assertIn("out-of-order", report.failures[2].reason)

    def test_failures_are_reported_without_silently_dropping_records(self):
        mixed_records = [dict(r) for r in RECORDS]
        mixed_records[1]["value"] = "oops"
        mixed_records[3]["record_id"] = "d1"
        mixed_records[3]["timestamp"] = "2026-01-01"
        mixed_records[7]["value"] = [[18]]

        report = validate_time_series_records(mixed_records)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.total_records, 10)
        self.assertEqual(report.valid_count + report.failed_count, report.total_records)
        self.assertEqual(report.failed_count, 3)

        reported = {(f.record_id, f.field) for f in report.failures}
        self.assertIn(("d2", "value"), reported)
        self.assertIn(("d1", "record_id"), reported)
        self.assertIn(("d1", "timestamp"), reported)
        self.assertIn(("d8", "value"), reported)


if __name__ == "__main__":
    unittest.main()
