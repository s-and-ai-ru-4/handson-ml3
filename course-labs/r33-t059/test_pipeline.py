"""Check prediction alignment after reordering and failures on invalid records."""

from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest

from pipeline import load_fixture, predict_fixture


LAB = Path(__file__).resolve().parent
BLACK = [[0, 0, 0, 0] for _ in range(4)]
DIAGONAL = [
    [255, 0, 0, 0],
    [0, 255, 0, 0],
    [0, 0, 255, 0],
    [0, 0, 0, 255],
]
SPLIT_NAMES = ("train", "validation", "test")
EXPECTED_LABELS = {"black": 0, "diagonal": 1}
SEED = 5


def by_id(predictions):
    return {row["record_id"]: (row["split"], row["predicted_label"]) for row in predictions}


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture(LAB / "fixture.json")

    def test_literal_fixture_and_disjoint_splits(self):
        self.assertEqual(self.fixture["data_kind"], "synthetic")
        records = self.fixture["records"]
        self.assertEqual(len(records), 6)
        self.assertEqual(len({row["record_id"] for row in records}), 6)
        self.assertEqual(self.fixture["splits"], {split: [f"{split}-group"] for split in SPLIT_NAMES})
        for split in SPLIT_NAMES:
            rows = [row for row in records if row["group_id"] == f"{split}-group"]
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                {row["record_id"]: (row["label"], row["pixels"]) for row in rows},
                {f"{split}-black": (0, BLACK), f"{split}-diagonal": (1, DIAGONAL)},
            )

    def test_fixture_predictions_match_expected_labels_and_splits(self):
        predictions = predict_fixture(self.fixture)
        self.assertEqual(len(predictions), 6)
        for row in predictions:
            with self.subTest(record=row["record_id"]):
                split, kind = row["record_id"].rsplit("-", 1)
                self.assertEqual(row["split"], split)
                self.assertEqual(row["predicted_label"], EXPECTED_LABELS[kind])

    def test_seeded_record_shuffle_preserves_predictions_after_id_alignment(self):
        records = self.fixture["records"]
        original = [record["record_id"] for record in records]
        baseline = predict_fixture(self.fixture)
        shuffled_records = records.copy()
        random.Random(SEED).shuffle(shuffled_records)
        shuffled_ids = [record["record_id"] for record in shuffled_records]
        self.assertNotEqual(shuffled_ids, original)

        perturbed = predict_fixture(dict(self.fixture, records=shuffled_records))
        self.assertEqual([row["record_id"] for row in baseline], original)
        self.assertEqual([row["record_id"] for row in perturbed], shuffled_ids)
        self.assertNotEqual(baseline, perturbed)
        self.assertEqual(by_id(baseline), by_id(perturbed))
        self.assertEqual([record["record_id"] for record in records], original)

    def test_all_fixture_record_permutations_preserve_id_aligned_predictions(self):
        baseline = by_id(predict_fixture(self.fixture))
        orders_tested = 0
        for order in permutations(self.fixture["records"]):
            prediction = predict_fixture(dict(self.fixture, records=list(order)))
            self.assertEqual(by_id(prediction), baseline)
            self.assertEqual(
                [row["record_id"] for row in prediction],
                [record["record_id"] for record in order],
            )
            orders_tested += 1
        self.assertEqual(orders_tested, 720)

    def test_only_training_labels_affect_predictions(self):
        baseline = predict_fixture(self.fixture)
        for record in self.fixture["records"]:
            if record["group_id"] != "train-group":
                record["label"] = 1 - record["label"]
        self.assertEqual(predict_fixture(self.fixture), baseline)

        for record in self.fixture["records"]:
            if record["group_id"] == "train-group":
                record["label"] = 1 - record["label"]
        flipped = predict_fixture(self.fixture)
        self.assertEqual(
            [row["predicted_label"] for row in flipped],
            [1 - row["predicted_label"] for row in baseline],
        )

    def test_threshold_tie_and_off_diagonal_pixels(self):
        pixels = self.fixture["records"][4]["pixels"]
        pixels[0][0] = pixels[1][1] = 255
        pixels[0][1] = 255
        self.assertEqual(by_id(predict_fixture(self.fixture))["test-black"], ("test", 0))
        pixels[2][2] = 1
        self.assertEqual(by_id(predict_fixture(self.fixture))["test-black"], ("test", 1))

    def test_fit_uses_all_training_records(self):
        additional = self.fixture["records"][2]
        additional["group_id"] = "train-group"
        additional["pixels"][0][0] = 200
        probe = self.fixture["records"][4]["pixels"]
        probe[0][0] = probe[1][1] = 255
        probe[2][2] = 50
        # The label 0 mean becomes 100, so a sum of 560 is a tie.
        self.assertEqual(by_id(predict_fixture(self.fixture))["test-black"], ("test", 0))
        probe[2][2] = 51
        self.assertEqual(by_id(predict_fixture(self.fixture))["test-black"], ("test", 1))

    def test_rejects_training_data_without_two_distinct_class_means(self):
        training_diagonal = self.fixture["records"][1]
        training_diagonal["pixels"] = deepcopy(BLACK)
        with self.assertRaisesRegex(ValueError, "training label means must differ"):
            predict_fixture(self.fixture)
        training_diagonal["label"] = 0
        with self.assertRaisesRegex(ValueError, "training split must contain both labels"):
            predict_fixture(self.fixture)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture(LAB / "fixture.json")

    def test_rejects_missing_or_unknown_record_fields(self):
        for field in ("record_id", "group_id", "pixels", "label"):
            with self.subTest(field=field):
                fixture = deepcopy(self.fixture)
                del fixture["records"][0][field]
                with self.assertRaisesRegex(ValueError, r"records\[0\].*exactly these fields"):
                    predict_fixture(fixture)
        self.fixture["records"][0]["unknown"] = True
        with self.assertRaisesRegex(ValueError, "exactly these fields"):
            predict_fixture(self.fixture)

    def test_rejects_duplicate_record_ids_across_groups(self):
        self.fixture["records"][4]["record_id"] = "train-black"
        with self.assertRaisesRegex(ValueError, "duplicate record ID 'train-black'"):
            predict_fixture(self.fixture)

    def test_rejects_incompatible_dimensions(self):
        for pixels, message in (
            (BLACK[:3], "exactly 4 rows"),
            (BLACK + [[0] * 4], "exactly 4 rows"),
            ([0] * 16, "exactly 4 rows"),
            (tuple(BLACK), "exactly 4 rows"),
            (BLACK[:3] + [[0, 0, 0]], "exactly 4 pixels"),
            (BLACK[:3] + [[0, 0, 0, 0, 0]], "exactly 4 pixels"),
            (BLACK[:3] + [tuple(BLACK[0])], "exactly 4 pixels"),
        ):
            with self.subTest(pixels=pixels):
                self.fixture["records"][0]["pixels"] = pixels
                with self.assertRaisesRegex(ValueError, message):
                    predict_fixture(self.fixture)

    def test_rejects_invalid_pixel_values(self):
        for value in (-1, 256, True, 0.0, None, "0", float("nan"), [0, 0, 0]):
            with self.subTest(value=value):
                self.fixture["records"][0]["pixels"][1][2] = value
                with self.assertRaisesRegex(ValueError, r"pixels\[1\]\[2\].*integer in \[0, 255\]"):
                    predict_fixture(self.fixture)

    def test_rejects_invalid_labels_or_ids(self):
        for field, value, message in (
            ("record_id", " ", "nonempty string"),
            ("record_id", 1, "nonempty string"),
            ("group_id", "", "nonempty string"),
            ("group_id", "undeclared", "missing from fixture.splits"),
            ("label", 2, "integer 0 or 1"),
            ("label", False, "integer 0 or 1"),
        ):
            with self.subTest(field=field, value=value):
                fixture = deepcopy(self.fixture)
                fixture["records"][0][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    predict_fixture(fixture)

    def test_rejects_ambiguous_or_incomplete_split_declarations(self):
        for groups, message in (
            ([], "nonempty list"),
            (["test-group", "test-group"], "appears more than once"),
            (["train-group"], "appears more than once"),
            (["test-group", "unused"], "group IDs have no records"),
            (["replacement"], "missing from fixture.splits"),
            ([3], "nonempty string"),
        ):
            with self.subTest(groups=groups):
                self.fixture["splits"]["test"] = groups
                with self.assertRaisesRegex(ValueError, message):
                    predict_fixture(self.fixture)

    def test_rejects_invalid_fixture_schema(self):
        for fixture, message in (
            ([], "fixture must have exactly"),
            (dict(self.fixture, unknown=True), "fixture must have exactly"),
            (dict(self.fixture, data_kind="real"), "data_kind must be 'synthetic'"),
            (dict(self.fixture, records=[]), "records must be a nonempty list"),
            (dict(self.fixture, splits={"train": ["train-group"]}), "fixture.splits must have exactly"),
        ):
            with self.subTest(fixture=fixture):
                with self.assertRaisesRegex(ValueError, message):
                    predict_fixture(fixture)

    def test_json_loader_rejects_invalid_documents(self):
        del self.fixture["records"][0]["label"]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            with self.assertRaises(FileNotFoundError):
                load_fixture(path)
            for raw, message in (
                (b'{"records":', "Expecting value"),
                (b'{"record_id":"a","record_id":"b"}', "duplicate JSON key"),
                (b'{"pixels":NaN}', "invalid JSON constant"),
                (b'{"pixels":Infinity}', "invalid JSON constant"),
                (b'\xff', "invalid start byte"),
                (json.dumps(self.fixture).encode(), r"records\[0\].*exactly these fields"),
            ):
                with self.subTest(message=message):
                    path.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, message):
                        load_fixture(path)
