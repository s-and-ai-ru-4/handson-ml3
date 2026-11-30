"""Check the saved-model contract on a bounded synthetic fixture."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from pipeline import (
    ROUND_TRIP_TOLERANCE,
    fit_model,
    load_fixture,
    load_model,
    predict,
    save_model,
)


LAB = Path(__file__).resolve().parent
BLACK = [[0, 0, 0, 0] for _ in range(4)]
DIAGONAL = [
    [255, 0, 0, 0],
    [0, 255, 0, 0],
    [0, 0, 255, 0],
    [0, 0, 0, 255],
]
EXPECTED_PREDICTIONS = {
    0: {"label": 0, "score": -0.25},
    1: {"label": 1, "score": 0.25},
}
SEED = 42


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture(LAB / "fixture.json")

    def test_literal_images_and_group_disjoint_splits(self):
        records = self.fixture["records"]
        self.assertEqual(self.fixture["data_kind"], "synthetic")
        self.assertEqual(len(records), 6)
        self.assertEqual(len({record["record_id"] for record in records}), 6)
        self.assertEqual(Counter(record["label"] for record in records), {0: 3, 1: 3})
        for record in records:
            self.assertEqual(record["pixels"], (BLACK, DIAGONAL)[record["label"]])

        seen = set()
        self.assertEqual(set(self.fixture["splits"]), {"train", "validation", "test"})
        for groups in self.fixture["splits"].values():
            self.assertTrue(seen.isdisjoint(groups))
            seen.update(groups)
            labels = [record["label"] for record in records if record["group_id"] in groups]
            self.assertCountEqual(labels, [0, 1])
        self.assertEqual(seen, {record["group_id"] for record in records})

    def test_fit_uses_only_training_groups_and_is_order_independent(self):
        original = fit_model(self.fixture)
        changed = deepcopy(self.fixture)
        for record in changed["records"]:
            if record["group_id"] not in changed["splits"]["train"]:
                record["pixels"] = [[127] * 4 for _ in range(4)]
                record["label"] = 1 - record["label"]
        random.Random(SEED).shuffle(changed["records"])
        self.assertEqual(fit_model(changed), original)

        training_black = next(record for record in changed["records"] if record["record_id"] == "train-black")
        training_black["pixels"][0][0] = 255
        updated = fit_model(changed)["parameters"]["centroids"]
        self.assertEqual(updated["0"][0], 1.0)
        self.assertEqual(updated["1"], original["parameters"]["centroids"]["1"])

    def test_fit_averages_normalized_pixels_by_label(self):
        extra_training_black = next(
            record for record in self.fixture["records"] if record["record_id"] == "validation-black"
        )
        extra_training_black["group_id"] = "train-group"
        extra_training_black["pixels"][0][1] = 127
        centroids = fit_model(self.fixture)["parameters"]["centroids"]
        self.assertEqual(centroids["0"][1], 127 / (255 * 2))
        self.assertEqual(centroids["1"][1], 0.0)

    def test_fixture_rejects_bad_records(self):
        for field, value, error in (
            ("record_id", "train-diagonal", "duplicate record ID"),
            ("record_id", " ", "nonempty string"),
            ("group_id", "unknown", "missing from fixture.splits"),
            ("group_id", 1, "nonempty string"),
            ("label", True, "integer 0 or 1"),
            ("label", 2, "integer 0 or 1"),
            ("pixels", [[0]], "exactly 4 rows"),
            ("extra", 0, "exactly these keys"),
        ):
            with self.subTest(field=field, value=value):
                fixture = deepcopy(self.fixture)
                fixture["records"][0][field] = value
                with self.assertRaisesRegex(ValueError, error):
                    fit_model(fixture)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            fixture = deepcopy(self.fixture)
            del fixture["records"][0]["label"]
            path.write_text(json.dumps(fixture), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"fixture.records\[0\]"):
                load_fixture(path)

    def test_fixture_rejects_invalid_split_declarations(self):
        for split, groups, error in (
            ("train", [], "nonempty list"),
            ("test", ["train-group"], "declared more than once"),
            ("test", ["test-group", "test-group"], "declared more than once"),
            ("test", ["test-group", "unused"], "have no records"),
            ("holdout", ["unused"], "exactly these keys"),
        ):
            with self.subTest(split=split, groups=groups):
                fixture = deepcopy(self.fixture)
                fixture["splits"][split] = groups
                with self.assertRaisesRegex(ValueError, error):
                    fit_model(fixture)

    def test_fit_requires_both_training_labels(self):
        self.fixture["records"][0]["label"] = 1
        with self.assertRaisesRegex(ValueError, "training split.*label 0"):
            fit_model(self.fixture)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture(LAB / "fixture.json")
        self.model = load_model(LAB / "model.json")

    def test_fixture_predictions(self):
        for record in self.fixture["records"]:
            with self.subTest(record=record["record_id"]):
                result = predict(self.model, {"pixels": record["pixels"]})
                expected = EXPECTED_PREDICTIONS[record["label"]]
                self.assertEqual(result["label"], expected["label"])
                self.assertAlmostEqual(
                    result["score"], expected["score"], delta=ROUND_TRIP_TOLERANCE
                )

    def test_predictions_accept_intermediate_intensity_and_tie_goes_to_zero(self):
        pixels = deepcopy(BLACK)
        pixels[0][0] = pixels[1][1] = 255
        pixels[0][1] = 100
        self.assertEqual(predict(self.model, {"pixels": pixels}), {"label": 0, "score": 0.0})
        pixels[2][2] = 128
        self.assertEqual(predict(self.model, {"pixels": pixels})["label"], 1)

    def test_save_and_reload_agree_at_explicit_tolerance(self):
        fitted = fit_model(self.fixture)
        self.assertEqual(fitted, self.model)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_model(fitted, path)
            reloaded = load_model(path)
            self.assertEqual(reloaded, fitted)
            self.assertEqual(path.read_bytes(), (LAB / "model.json").read_bytes())

        for record in self.fixture["records"]:
            with self.subTest(record=record["record_id"]):
                request = {"pixels": record["pixels"]}
                before = predict(fitted, request)
                after = predict(reloaded, request)
                self.assertEqual(before["label"], after["label"])
                self.assertAlmostEqual(
                    before["score"], after["score"], delta=ROUND_TRIP_TOLERANCE
                )

    def test_predict_rejects_invalid_request_schemas(self):
        for request in (None, [], BLACK, {}, {"pixels": BLACK, "label": 0}, {"image": BLACK}):
            with self.subTest(request=request):
                with self.assertRaisesRegex(ValueError, "request must be an object.*pixels"):
                    predict(self.model, request)

    def test_predict_rejects_incorrect_dimensions(self):
        for pixels, error in (
            (BLACK[:3], "exactly 4 rows"),
            (BLACK + [BLACK[0]], "exactly 4 rows"),
            (BLACK[:-1] + [[0, 0, 0]], "exactly 4 pixels"),
            ([[0] * 5] * 4, "exactly 4 pixels"),
            ([0] * 16, "exactly 4 rows"),
            (tuple(BLACK), "exactly 4 rows"),
            ([tuple(row) for row in BLACK], "exactly 4 pixels"),
        ):
            with self.subTest(pixels=pixels):
                with self.assertRaisesRegex(ValueError, error):
                    predict(self.model, {"pixels": pixels})

    def test_predict_rejects_invalid_pixel_values(self):
        for invalid in (-1, 256, 1.0, True, "0", None, float("nan"), float("inf"), [0, 0, 0]):
            with self.subTest(value=invalid):
                pixels = deepcopy(BLACK)
                pixels[2][3] = invalid
                with self.assertRaisesRegex(ValueError, r"pixels\[2\]\[3\].*integer in \[0, 255\]"):
                    predict(self.model, {"pixels": pixels})

    def test_load_rejects_unsupported_or_noninteger_versions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            for version in (0, 2, True, "1", 1.0, None):
                with self.subTest(version=version):
                    path.write_text(json.dumps(dict(self.model, version=version)), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "unsupported model version"):
                        load_model(path)

    def test_rejects_incompatible_model_schema_and_parameters(self):
        for keys, value, error in (
            (("unexpected",), None, "model must be an object"),
            (("config", "unexpected"), None, "model.config must be an object"),
            (("config", "algorithm"), "different", "model.config.algorithm"),
            (("config", "height"), 5, "model.config.height"),
            (("config", "width"), 4.0, "model.config.width"),
            (("config", "pixel_max"), 1, "model.config.pixel_max"),
            (("parameters",), {}, "model.parameters must be an object"),
            (("parameters", "centroids"), {"0": [0] * 16}, "centroids must be an object"),
            (("parameters", "centroids", "1"), [0] * 15, "centroid 1 must contain 16 values"),
            (("parameters", "centroids", "0", 0), 2, "finite number in"),
            (("parameters", "centroids", "0", 0), True, "finite number in"),
            (("parameters", "centroids", "0", 0), "0", "finite number in"),
        ):
            with self.subTest(keys=keys, value=value), TemporaryDirectory() as directory:
                model = deepcopy(self.model)
                parent = model
                for key in keys[:-1]:
                    parent = parent[key]
                parent[keys[-1]] = value
                path = Path(directory) / "model.json"
                save_model(self.model, path)
                valid_json = path.read_bytes()
                with self.assertRaisesRegex(ValueError, error):
                    save_model(model, path)
                self.assertEqual(path.read_bytes(), valid_json)
                with self.assertRaisesRegex(ValueError, error):
                    predict(model, {"pixels": BLACK})
                path.write_text(json.dumps(model), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, error):
                    load_model(path)

    def test_rejects_malformed_json_and_missing_file(self):
        model_json = (LAB / "model.json").read_text(encoding="utf-8")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            with self.assertRaises(FileNotFoundError):
                load_model(path)
            for raw, error in (
                (b'{"version":', "Expecting value"),
                (b'{"version":1,"version":1}', "duplicate JSON key 'version'"),
                (b'\xff', "invalid start byte"),
                (b'{"value":NaN}', "invalid JSON constant"),
                (b'{"value":Infinity}', "invalid JSON constant"),
                (b'{"value":-Infinity}', "invalid JSON constant"),
                (model_json.replace("0.0", "1e309", 1).encode(), "finite number in"),
            ):
                with self.subTest(error=error):
                    path.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, error):
                        load_model(path)

    def test_inference_from_artifact_with_no_fixture_network_or_credentials(self):
        script = """
import json
import sys

def deny_network(event, _args):
    if event.startswith("socket."):
        raise RuntimeError("network access attempted")

sys.addaudithook(deny_network)
sys.path.insert(0, ".")
from pipeline import load_model, predict

print(json.dumps(predict(load_model("model.json"), json.load(sys.stdin))))
"""
        with TemporaryDirectory() as directory:
            for name in ("pipeline.py", "model.json"):
                shutil.copyfile(LAB / name, Path(directory) / name)
            completed = subprocess.run(
                [sys.executable, "-I", "-B", "-S", "-c", script],
                cwd=directory,
                env={},
                input=json.dumps({"pixels": DIAGONAL}),
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            )
        self.assertEqual(json.loads(completed.stdout), {"label": 1, "score": 0.25})
