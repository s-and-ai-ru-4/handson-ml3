"""Verify the configuration contract and synthetic pipeline reproducibility."""

from copy import deepcopy
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pipeline import load_config, load_fixture, reconstruct, save_config


LAB = Path(__file__).resolve().parent
BLACK = [[0, 0, 0, 0] for _ in range(4)]
DIAGONAL = [
    [255, 0, 0, 0],
    [0, 255, 0, 0],
    [0, 0, 255, 0],
    [0, 0, 0, 255],
]
EXPECTED_SPLITS = {
    "train": ["train-black", "train-diagonal"],
    "validation": ["validation-black", "validation-diagonal"],
    "test": ["test-black", "test-diagonal"],
}
EXPECTED_LABELS = {"black": 0, "diagonal": 1}


def record_ids(splits):
    return {split: [record["record_id"] for record in records] for split, records in splits.items()}


def predictions(splits, classifier):
    return {
        record["record_id"]: classifier.predict(record["pixels"])
        for records in splits.values()
        for record in records
    }


class ReconstructionTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(LAB / "config.json")
        self.fixture = load_fixture(LAB / "fixture.json")

    def test_literal_fixture_and_disjoint_groups(self):
        self.assertEqual(self.fixture["data_kind"], "synthetic")
        self.assertEqual(len(self.fixture["records"]), 6)
        splits, _ = reconstruct(self.config, self.fixture)
        self.assertEqual(record_ids(splits), EXPECTED_SPLITS)
        seen = set()
        for split, records in splits.items():
            groups = {record["group_id"] for record in records}
            self.assertEqual(groups, {f"{split}-group"})
            self.assertTrue(groups.isdisjoint(seen))
            seen.update(groups)
            for record, label in zip(records, (0, 1)):
                self.assertEqual(record["label"], label)
                self.assertEqual(record["pixels"], (BLACK, DIAGONAL)[label])
        self.assertCountEqual(self.fixture["group_ids"], seen)

    def test_predictions_match_fixture_expectations(self):
        splits, classifier = reconstruct(self.config, self.fixture)
        self.assertEqual(classifier.feature, (2, 2))
        self.assertEqual(classifier.midpoint, Fraction(255, 2))
        for record_id, label in predictions(splits, classifier).items():
            with self.subTest(record=record_id):
                kind = record_id.rsplit("-", 1)[1]
                self.assertEqual(label, EXPECTED_LABELS[kind])

    def test_reloaded_config_reconstructs_same_splits_and_predictions(self):
        splits, classifier = reconstruct(self.config, self.fixture)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            save_config(self.config, path)
            reloaded_config = load_config(path)
            self.assertEqual(reloaded_config, self.config)
            self.assertEqual(path.read_bytes(), (LAB / "config.json").read_bytes())
        reloaded_splits, reloaded_classifier = reconstruct(reloaded_config, self.fixture)
        self.assertEqual(record_ids(reloaded_splits), EXPECTED_SPLITS)
        self.assertEqual(reloaded_splits, splits)
        self.assertEqual(reloaded_classifier, classifier)
        self.assertEqual(predictions(reloaded_splits, reloaded_classifier), predictions(splits, classifier))

    def test_reconstruction_uses_explicit_group_assignments_not_fixture_order(self):
        self.fixture["records"].reverse()
        self.fixture["group_ids"].reverse()
        original, _ = reconstruct(self.config, self.fixture)
        self.assertEqual(record_ids(original), EXPECTED_SPLITS)
        self.config["split_ids"]["train"], self.config["split_ids"]["test"] = (
            self.config["split_ids"]["test"], self.config["split_ids"]["train"]
        )
        changed, _ = reconstruct(self.config, self.fixture)
        self.assertEqual(record_ids(changed), dict(
            EXPECTED_SPLITS, train=EXPECTED_SPLITS["test"], test=EXPECTED_SPLITS["train"]
        ))

    def test_seed_and_feature_order_drive_tie_breaking(self):
        _, classifier = reconstruct(self.config, self.fixture)
        self.config["random_seed"] = 1
        _, changed_seed = reconstruct(self.config, self.fixture)
        self.config["random_seed"] = 42
        self.config["feature_order"].reverse()
        _, changed_order = reconstruct(self.config, self.fixture)
        self.assertEqual(changed_seed.feature, (0, 0))
        self.assertEqual(changed_order.feature, (1, 1))
        probe = deepcopy(BLACK)
        probe[2][2] = 255
        self.assertEqual(classifier.predict(probe), 1)
        self.assertEqual(changed_seed.predict(probe), 0)
        self.assertEqual(changed_order.predict(probe), 0)

    def test_only_training_images_and_labels_affect_the_classifier(self):
        _, original = reconstruct(self.config, self.fixture)
        for record in self.fixture["records"]:
            if record["group_id"] != "train-group":
                record["pixels"] = deepcopy(BLACK)
                record["label"] = 1 - record["label"]
        _, classifier = reconstruct(self.config, self.fixture)
        self.assertEqual(classifier, original)
        for record in self.fixture["records"]:
            if record["group_id"] == "train-group":
                record["label"] = 1 - record["label"]
        _, classifier = reconstruct(self.config, self.fixture)
        self.assertEqual(classifier.predict(BLACK), 1)
        self.assertEqual(classifier.predict(DIAGONAL), 0)

    def test_midpoint_tie_setting_and_adjacent_pixel_values(self):
        _, classifier = reconstruct(self.config, self.fixture)
        probe = deepcopy(BLACK)
        probe[2][2] = 127
        self.assertEqual(classifier.predict(probe), 0)
        probe[2][2] = 128
        self.assertEqual(classifier.predict(probe), 1)

        training_diagonal = next(
            record for record in self.fixture["records"] if record["record_id"] == "train-diagonal"
        )
        for index in range(4):
            training_diagonal["pixels"][index][index] = 254
        _, dark_tie = reconstruct(self.config, self.fixture)
        self.config["algorithm"]["midpoint_tie_label"] = 1
        _, bright_tie = reconstruct(self.config, self.fixture)
        probe[2][2] = 127
        self.assertEqual(dark_tie.predict(probe), 0)
        self.assertEqual(bright_tie.predict(probe), 1)

    def test_reconstruction_rejects_insufficient_signal_or_missing_class(self):
        training_diagonal = next(
            record for record in self.fixture["records"] if record["record_id"] == "train-diagonal"
        )
        training_diagonal["pixels"] = deepcopy(BLACK)
        training_diagonal["pixels"][0][0] = 1
        self.config["algorithm"]["min_mean_gap"] = 2
        with self.assertRaisesRegex(ValueError, "min_mean_gap"):
            reconstruct(self.config, self.fixture)
        training_diagonal["label"] = 0
        with self.assertRaisesRegex(ValueError, "contain both labels"):
            reconstruct(self.config, self.fixture)

    def test_predictions_reject_incompatible_dimensions(self):
        _, classifier = reconstruct(self.config, self.fixture)
        for pixels, message in (
            (BLACK[:3], "4 rows"),
            (BLACK + [[0] * 4], "4 rows"),
            ([0] * 16, "4 rows"),
            (tuple(BLACK), "4 rows"),
            (BLACK[:-1] + [[0, 0, 0]], "4 pixels"),
            (BLACK[:-1] + [[0] * 5], "4 pixels"),
        ):
            with self.subTest(pixels=pixels):
                with self.assertRaisesRegex(ValueError, message):
                    classifier.predict(pixels)

    def test_predictions_reject_invalid_pixel_values(self):
        _, classifier = reconstruct(self.config, self.fixture)
        for value in (-1, 256, True, 1.0, "0", None, float("nan"), [0, 0, 0]):
            with self.subTest(value=value):
                pixels = deepcopy(BLACK)
                pixels[1][3] = value
                with self.assertRaisesRegex(ValueError, r"pixels\[1\]\[3\].*integer in \[0, 255\]"):
                    classifier.predict(pixels)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(LAB / "config.json")
        self.fixture = load_fixture(LAB / "fixture.json")

    def test_load_and_save_reject_unknown_fields(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for location in (None, "algorithm", "split_ids"):
                with self.subTest(location=location):
                    config = deepcopy(self.config)
                    (config if location is None else config[location])["unknown"] = "invalid"
                    save_config(self.config, path)
                    valid_bytes = path.read_bytes()
                    with self.assertRaisesRegex(ValueError, "exactly these fields"):
                        save_config(config, path)
                    self.assertEqual(path.read_bytes(), valid_bytes)
                    path.write_text(json.dumps(config), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "exactly these fields"):
                        load_config(path)

    def test_load_rejects_unsupported_or_noninteger_versions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for version in (0, 2, "1", True, 1.0, None):
                with self.subTest(version=version):
                    path.write_text(json.dumps(dict(self.config, schema_version=version)), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "unsupported config.schema_version"):
                        load_config(path)

    def test_rejects_invalid_seed_shape_feature_order_and_algorithm(self):
        for keys, value, message in (
            (("random_seed",), -1, "random_seed"),
            (("random_seed",), 2**32, "random_seed"),
            (("random_seed",), True, "random_seed"),
            (("input_shape",), [4, 5], "input_shape"),
            (("input_shape",), [4, 4.0], "input_shape"),
            (("input_shape",), [4, 4, 1], "input_shape"),
            (("feature_order",), [[0, 0]], "all 16 pixel coordinates"),
            (("feature_order", 1), [0, 0], "each coordinate exactly once"),
            (("feature_order", 1), [0, 4], "column"),
            (("feature_order", 1), [0, True], "column"),
            (("feature_order", 1), [0], "row, column"),
            (("algorithm", "name"), "unknown", "algorithm.name"),
            (("algorithm", "min_mean_gap"), 0, "min_mean_gap"),
            (("algorithm", "min_mean_gap"), 256, "min_mean_gap"),
            (("algorithm", "midpoint_tie_label"), 2, "midpoint_tie_label"),
            (("algorithm", "midpoint_tie_label"), False, "midpoint_tie_label"),
        ):
            with self.subTest(keys=keys, value=value):
                config = deepcopy(self.config)
                parent = config
                for key in keys[:-1]:
                    parent = parent[key]
                parent[keys[-1]] = value
                with self.assertRaisesRegex(ValueError, message):
                    reconstruct(config, self.fixture)

    def test_rejects_contradictory_splits(self):
        for groups, message in (
            ([], "nonempty list"),
            (["test-group", "test-group"], "duplicate group IDs"),
            (["train-group"], "multiple splits"),
            (["unknown"], "must cover fixture groups.*test-group.*unknown"),
            (["test-group", "extra"], "must cover fixture groups.*extra"),
        ):
            with self.subTest(groups=groups):
                config = deepcopy(self.config)
                config["split_ids"]["test"] = groups
                with self.assertRaisesRegex(ValueError, message):
                    reconstruct(config, self.fixture)

    def test_rejects_invalid_fixture_records(self):
        for key, value, message in (
            ("record_id", "train-diagonal", "duplicate record ID"),
            ("record_id", "", "nonempty string"),
            ("group_id", "undeclared", "missing from fixture.group_ids"),
            ("label", False, "label.*integer"),
            ("pixels", [[0]], "4 rows"),
            ("extra", 0, "exactly these fields"),
        ):
            with self.subTest(key=key, value=value):
                fixture = deepcopy(self.fixture)
                fixture["records"][0][key] = value
                with self.assertRaisesRegex(ValueError, message):
                    reconstruct(self.config, fixture)
        self.fixture["group_ids"].append("empty-group")
        with self.assertRaisesRegex(ValueError, "group IDs have no records"):
            reconstruct(self.config, self.fixture)

    def test_json_rejects_invalid_syntax_duplicate_keys_and_nonfinite_constants(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for raw, message in (
                (b'{"schema_version":', "Expecting value"),
                (b'{"algorithm":{"name":"a","name":"b"}}', "duplicate JSON key 'name'"),
                (b'{"random_seed":NaN}', "invalid JSON constant"),
                (b'{"random_seed":Infinity}', "invalid JSON constant"),
                (b'\xff', "invalid start byte"),
            ):
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, message):
                        load_config(path)

    def test_load_fixture_rejects_missing_record_field(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            del self.fixture["records"][0]["label"]
            path.write_text(json.dumps(self.fixture), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"fixture\.records\[0\].*exactly these fields"):
                load_fixture(path)
