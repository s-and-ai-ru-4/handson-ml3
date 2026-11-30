"""Check the synthetic regression pipeline, error report and fixture contract."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from pipeline import analyze_fixture, load_fixture


LAB = Path(__file__).resolve().parent
EXPECTED_SPLITS = {"train": ["r1", "r2", "r3", "r4"], "validation": ["r5"], "test": ["r6"]}
EXPECTED_TARGETS = [1, 3, 5, 7, 9, 11]
EXPECTED_INJECTED_ERROR = {
    "record_id": "r6",
    "split": "test",
    "expected": 11,
    "predicted": 12,
    "reason_category": "injected_prediction_offset",
}
SEED = 42


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture(LAB / "fixture.json")

    def test_literal_fixture_and_disjoint_splits(self):
        self.assertEqual(self.fixture["data_kind"], "synthetic")
        self.assertEqual(self.fixture["fixture_kind"], "deterministic_formula")
        self.assertEqual(self.fixture["splits"], EXPECTED_SPLITS)
        records = self.fixture["records"]
        self.assertEqual([row["record_id"] for row in records], ["r1", "r2", "r3", "r4", "r5", "r6"])
        self.assertEqual([row["x1"] for row in records], list(range(6)))
        self.assertEqual([row["x2"] for row in records], [1] * 6)
        self.assertEqual([row["target"] for row in records], EXPECTED_TARGETS)
        self.assertTrue(all(row["target"] == 2 * row["x1"] + 1 for row in records))
        split_ids = [record_id for ids in self.fixture["splits"].values() for record_id in ids]
        self.assertCountEqual(split_ids, [row["record_id"] for row in records])

    def test_baseline_fits_the_line_and_reports_no_errors(self):
        result = analyze_fixture(self.fixture)
        self.assertEqual(result["data_kind"], "synthetic")
        self.assertEqual(result["model"], {"slope": "2", "intercept": "1"})
        self.assertEqual([row["predicted"] for row in result["predictions"]], EXPECTED_TARGETS)
        self.assertEqual(result["report"], {
            "evaluated_count": 6,
            "correct_count": 6,
            "error_count": 0,
            "error_counts_by_split": {"train": 0, "validation": 0, "test": 0},
            "error_counts_by_reason": {},
            "errors": [],
        })

    def test_error_report_contains_exactly_the_injected_prediction(self):
        report = analyze_fixture(self.fixture, inject_error=True)["report"]
        self.assertEqual(report["errors"], [EXPECTED_INJECTED_ERROR])
        self.assertEqual(report["error_count"], 1)
        self.assertEqual(report["correct_count"], 5)
        self.assertEqual(report["error_counts_by_split"], {"train": 0, "validation": 0, "test": 1})
        self.assertEqual(report["error_counts_by_reason"], {"injected_prediction_offset": 1})

    def test_injection_changes_only_r6_and_excludes_correct_predictions(self):
        original = deepcopy(self.fixture)
        baseline = analyze_fixture(self.fixture)
        injected = analyze_fixture(self.fixture, inject_error=True)
        self.assertEqual(injected["model"], baseline["model"])
        self.assertEqual(injected["predictions"][:-1], baseline["predictions"][:-1])
        self.assertEqual([row["predicted"] for row in injected["predictions"]], [1, 3, 5, 7, 9, 12])
        correct_ids = {
            row["record_id"] for row in injected["predictions"] if row["expected"] == row["predicted"]
        }
        self.assertEqual(correct_ids, {"r1", "r2", "r3", "r4", "r5"})
        self.assertTrue(correct_ids.isdisjoint(row["record_id"] for row in injected["report"]["errors"]))
        self.assertEqual(self.fixture, original)

    def test_error_aggregates_match_details_for_multiple_reasons(self):
        self.fixture["records"][4]["target"] = 15
        result = analyze_fixture(self.fixture, inject_error=True)
        report = result["report"]
        errors = report["errors"]
        self.assertEqual(errors, [
            {"record_id": "r5", "split": "validation", "expected": 15, "predicted": 9,
             "reason_category": "baseline_mismatch"},
            EXPECTED_INJECTED_ERROR,
        ])
        self.assertEqual(report["error_count"], len(errors))
        self.assertEqual(report["correct_count"] + report["error_count"], report["evaluated_count"])
        self.assertEqual(report["evaluated_count"], len(result["predictions"]))
        self.assertEqual(Counter(row["split"] for row in errors), Counter(report["error_counts_by_split"]))
        self.assertEqual(sum(report["error_counts_by_split"].values()), report["error_count"])
        self.assertEqual(report["error_counts_by_reason"], Counter(row["reason_category"] for row in errors))
        self.assertEqual(sum(report["error_counts_by_reason"].values()), report["error_count"])

    def test_injected_row_is_excluded_when_its_final_prediction_matches(self):
        self.fixture["records"][5]["target"] = 12
        self.assertEqual(analyze_fixture(self.fixture, inject_error=True)["report"]["errors"], [])

    def test_only_training_rows_affect_the_fit_and_split_order_is_deterministic(self):
        original = analyze_fixture(self.fixture)
        self.fixture["records"][4]["target"] = -20
        self.fixture["records"][5]["target"] = 50
        random.Random(SEED).shuffle(self.fixture["records"])
        changed = analyze_fixture(self.fixture)
        self.assertEqual(changed["model"], original["model"])
        self.assertEqual([row["record_id"] for row in changed["predictions"]], [
            record_id for ids in EXPECTED_SPLITS.values() for record_id in ids
        ])
        self.assertEqual([row["predicted"] for row in changed["predictions"]], EXPECTED_TARGETS)
        for record in self.fixture["records"]:
            if record["record_id"] in EXPECTED_SPLITS["train"]:
                record["target"] = 3 * record["x1"] - 2
        self.assertEqual(analyze_fixture(self.fixture)["model"], {"slope": "3", "intercept": "-2"})

    def test_rounding_uses_exact_arithmetic_and_ties_to_even(self):
        for index, record in enumerate(self.fixture["records"][:4]):
            record["x1"] = 2 * index
            record["target"] = index
        self.fixture["records"][4].update(x1=1, target=0)
        self.fixture["records"][5].update(x1=3, target=2)
        result = analyze_fixture(self.fixture)
        self.assertEqual(result["model"], {"slope": "1/2", "intercept": "0"})
        self.assertEqual([row["predicted"] for row in result["predictions"][-2:]], [0, 2])

    def test_fit_rejects_constant_training_feature(self):
        for record in self.fixture["records"][:4]:
            record["x1"] = 0
        with self.assertRaisesRegex(ValueError, "two distinct x1 values"):
            analyze_fixture(self.fixture)

    def test_injection_requires_r6_in_the_test_split(self):
        self.fixture["splits"]["test"], self.fixture["splits"]["validation"] = (
            self.fixture["splits"]["validation"], self.fixture["splits"]["test"]
        )
        self.assertEqual(analyze_fixture(self.fixture)["report"]["error_count"], 0)
        with self.assertRaisesRegex(ValueError, "requires 'r6' in the test split"):
            analyze_fixture(self.fixture, inject_error=True)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture(LAB / "fixture.json")

    def test_rejects_nonboolean_injection_flags(self):
        for value in (0, 1, "true", None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "inject_error must be a boolean"):
                    analyze_fixture(self.fixture, inject_error=value)

    def test_rejects_incompatible_fixture_schemas(self):
        for fixture, message in (
            ([], "fixture must have exactly"),
            (dict(self.fixture, extra=True), "fixture must have exactly"),
            (dict(self.fixture, data_kind="real"), "must declare data_kind"),
            (dict(self.fixture, fixture_kind="unknown"), "must declare data_kind"),
            (dict(self.fixture, records=[]), "records must be a nonempty list"),
            (dict(self.fixture, splits={"train": ["r1"]}), "splits must have exactly"),
        ):
            with self.subTest(fixture=fixture):
                with self.assertRaisesRegex(ValueError, message):
                    analyze_fixture(fixture)

    def test_rejects_duplicate_or_invalid_record_ids_and_invalid_values(self):
        for field, value, message in (
            ("record_id", "r2", "duplicate record ID"),
            ("record_id", " r1", "nonempty string"),
            ("record_id", 1, "nonempty string"),
            ("x1", True, "x1 must be an integer"),
            ("x1", 0.0, "x1 must be an integer"),
            ("x2", False, "x2 must be an integer"),
            ("x2", 0, "x2 must be 1"),
            ("target", "1", "target must be an integer"),
            ("target", float("nan"), "target must be an integer"),
            ("extra", 0, "must have exactly these fields"),
        ):
            with self.subTest(field=field, value=value):
                fixture = deepcopy(self.fixture)
                fixture["records"][0][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    analyze_fixture(fixture)

    def test_rejects_unknown_overlapping_missing_or_empty_splits(self):
        for split, ids, message in (
            ("test", ["r7"], "unknown record ID 'r7'"),
            ("test", ["r5"], "appears more than once"),
            ("test", ["r6", "r6"], "appears more than once"),
            ("train", ["r1", "r2", "r3"], "missing split assignment.*r4"),
            ("test", [], "nonempty list"),
            ("test", [6], "nonempty string"),
            ("test", "r6", "nonempty list"),
        ):
            with self.subTest(split=split, ids=ids):
                fixture = deepcopy(self.fixture)
                fixture["splits"][split] = ids
                with self.assertRaisesRegex(ValueError, message):
                    analyze_fixture(fixture)

    def test_loader_rejects_missing_record_field(self):
        del self.fixture["records"][0]["target"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            path.write_text(json.dumps(self.fixture), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"records\[0\] must have exactly"):
                load_fixture(path)

    def test_loader_rejects_invalid_json_duplicate_keys_and_nonfinite_constants(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            for raw, message in (
                (b'{"records":', "Expecting value"),
                (b'{"splits":{"train":[],"train":[]}}', "duplicate JSON key 'train'"),
                (b'{"target":Infinity}', "invalid JSON constant"),
                (b'{"target":NaN}', "invalid JSON constant"),
                (b'\xff', "invalid start byte"),
            ):
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, message):
                        load_fixture(path)

    def test_loader_reports_missing_files(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_fixture(Path(directory) / "fixture.json")
