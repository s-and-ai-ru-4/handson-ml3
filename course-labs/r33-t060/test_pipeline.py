"""Verify binary32 preprocessing, split isolation and invalid inputs."""

from copy import deepcopy
from inspect import signature
import json
from pathlib import Path
import random
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pipeline import load_fixture, transform, transform_fixture


LAB = Path(__file__).resolve().parent
BLACK = [[0, 0, 0, 0] for _ in range(4)]
DIAGONAL = [
    [255, 0, 0, 0],
    [0, 255, 0, 0],
    [0, 0, 255, 0],
    [0, 0, 0, 255],
]
EXPECTED_WHITE = 1.0
SEED = 42
SPLIT_NAMES = ("train", "validation", "test")


class TransformTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture(LAB / "fixture.json")

    def test_literal_fixture_has_six_records_and_disjoint_groups(self):
        self.assertEqual(self.fixture["data_kind"], "synthetic")
        records = self.fixture["records"]
        self.assertEqual(len(records), 6)
        self.assertEqual(len({row["record_id"] for row in records}), 6)
        self.assertEqual(self.fixture["splits"], {split: [f"{split}-group"] for split in SPLIT_NAMES})
        for split in SPLIT_NAMES:
            group_records = [row for row in records if row["group_id"] == f"{split}-group"]
            self.assertEqual(len(group_records), 2)
            self.assertEqual(
                {row["record_id"]: (row["label"], row["pixels"]) for row in group_records},
                {f"{split}-black": (0, BLACK), f"{split}-diagonal": (1, DIAGONAL)},
            )

    def test_fixture_outputs_have_expected_values_and_preserve_metadata(self):
        outputs = transform_fixture(self.fixture)
        for split in SPLIT_NAMES:
            self.assertEqual([row["record_id"] for row in outputs[split]], [
                f"{split}-black", f"{split}-diagonal",
            ])
            for label, row in enumerate(outputs[split]):
                with self.subTest(record=row["record_id"]):
                    self.assertEqual(row["group_id"], f"{split}-group")
                    self.assertEqual(row["label"], label)
                    expected = [
                        [[EXPECTED_WHITE if label == 1 and i == j else 0.0] for j in range(4)]
                        for i in range(4)
                    ]
                    self.assertEqual(row["image"].tolist(), expected)

    def test_all_fixture_images_expose_binary32_and_real_channel_axis(self):
        outputs = transform_fixture(self.fixture)
        for rows in outputs.values():
            for row in rows:
                with self.subTest(record=row["record_id"]):
                    image = row["image"]
                    self.assertIsInstance(image, memoryview)
                    self.assertEqual((image.format, image.itemsize), ("f", 4))
                    self.assertEqual((image.ndim, image.shape), (3, (4, 4, 1)))
                    self.assertEqual((image.strides, image.nbytes), ((16, 4, 4), 64))
                    self.assertTrue(image.readonly)
                    self.assertEqual(image[3, 3, 0], float(row["label"]))

    def test_nonbinary_intensities_match_known_binary32_bit_patterns(self):
        image = transform([[0, 1, 128, 255]] + deepcopy(BLACK[:3]))
        self.assertEqual(
            struct.unpack("=4I", image.tobytes()[:16]),
            (0x00000000, 0x3B808081, 0x3F008081, 0x3F800000),
        )
        self.assertEqual(image.tolist()[0], [
            [0.0], [0.003921568859368563], [0.501960813999176], [1.0],
        ])
        self.assertNotEqual(image[0, 2, 0], 128 / 255)

    def test_all_uint8_intensities_scale_with_binary32_precision(self):
        levels = list(range(256))
        random.Random(SEED).shuffle(levels)
        for start in range(0, len(levels), 16):
            pixels = [levels[index:index + 4] for index in range(start, start + 16, 4)]
            image = transform(pixels)
            for row in range(4):
                for column in range(4):
                    value = image[row, column, 0]
                    self.assertGreaterEqual(value, 0.0)
                    self.assertLessEqual(value, 1.0)
                    self.assertAlmostEqual(value, pixels[row][column] / 255, delta=2**-25)

    def test_held_out_calls_cannot_fit_or_change_later_transforms(self):
        self.assertEqual(tuple(signature(transform).parameters), ("pixels",))
        with self.assertRaises(TypeError):
            transform(BLACK, fit=True)
        self.assertFalse(hasattr(transform, "fit"))
        self.assertFalse(hasattr(transform, "partial_fit"))

        probe = [[128] * 4 for _ in range(4)]
        before = transform(probe)
        held_out_groups = self.fixture["splits"]["validation"] + self.fixture["splits"]["test"]
        held_out = [row for row in self.fixture["records"] if row["group_id"] in held_out_groups]
        random.Random(SEED).shuffle(held_out)
        self.assertEqual(len(held_out), 4)
        for row in held_out:
            transform(row["pixels"])
        after = transform(probe)
        self.assertEqual(before.tobytes(), after.tobytes())
        self.assertIsNot(before.obj, after.obj)

    def test_transform_does_not_mutate_or_alias_input(self):
        pixels = deepcopy(DIAGONAL)
        image = transform(pixels)
        self.assertEqual(pixels, DIAGONAL)
        pixels[0][0] = 0
        self.assertEqual(image[0, 0, 0], 1.0)
        with self.assertRaises(TypeError):
            image[0, 0, 0] = 0.0

    def test_transform_rejects_incompatible_dimensions(self):
        for pixels, message in (
            (None, "exactly 4 rows"),
            (BLACK[:3], "exactly 4 rows"),
            (BLACK + [[0] * 4], "exactly 4 rows"),
            ([0] * 16, "exactly 4 rows"),
            (tuple(BLACK), "exactly 4 rows"),
            (BLACK[:3] + [[0, 0, 0]], "exactly 4 pixels"),
            (BLACK[:3] + [[0, 0, 0, 0, 0]], "exactly 4 pixels"),
            (BLACK[:3] + [tuple(BLACK[0])], "exactly 4 pixels"),
        ):
            with self.subTest(pixels=pixels):
                with self.assertRaisesRegex(ValueError, message):
                    transform(pixels)

    def test_transform_rejects_invalid_pixel_values(self):
        for value in (-1, 256, True, 0.0, None, "0", float("nan"), [0]):
            with self.subTest(value=value):
                pixels = deepcopy(BLACK)
                pixels[1][2] = value
                with self.assertRaisesRegex(ValueError, r"pixels\[1\]\[2\].*integer in \[0, 255\]"):
                    transform(pixels)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = load_fixture(LAB / "fixture.json")

    def test_rejects_split_contamination_before_any_transform(self):
        for split in ("validation", "test"):
            with self.subTest(split=split):
                contaminated = deepcopy(self.fixture)
                contaminated["splits"][split].append("train-group")
                with patch("pipeline.transform", wraps=transform) as preprocess:
                    with self.assertRaisesRegex(
                        ValueError, rf"group ID 'train-group' is declared more than once \(train, {split}\)"
                    ):
                        transform_fixture(contaminated)
                    preprocess.assert_not_called()

    def test_json_loader_rejects_contaminated_split_declarations(self):
        self.fixture["splits"]["test"].append("train-group")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "contaminated.json"
            path.write_text(json.dumps(self.fixture), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "group ID 'train-group' is declared more than once"):
                load_fixture(path)

    def test_rejects_duplicate_record_ids_across_splits(self):
        self.fixture["records"][4]["record_id"] = "train-black"
        with self.assertRaisesRegex(ValueError, "duplicate record ID 'train-black'"):
            transform_fixture(self.fixture)

    def test_rejects_missing_and_unknown_record_fields(self):
        for field in ("record_id", "group_id", "pixels", "label"):
            with self.subTest(field=field):
                changed = deepcopy(self.fixture)
                del changed["records"][0][field]
                with self.assertRaisesRegex(ValueError, r"records\[0\].*exactly these fields"):
                    transform_fixture(changed)
        self.fixture["records"][0]["unknown"] = True
        with self.assertRaisesRegex(ValueError, "exactly these fields"):
            transform_fixture(self.fixture)

    def test_invalid_last_record_prevents_transforming_any_split(self):
        self.fixture["records"][-1]["pixels"][3][3] = 256
        with patch("pipeline.transform", wraps=transform) as preprocess:
            with self.assertRaisesRegex(ValueError, r"records\[5\]\.pixels\[3\]\[3\].*255"):
                transform_fixture(self.fixture)
            preprocess.assert_not_called()

    def test_rejects_unassigned_empty_or_duplicate_group_declarations(self):
        for groups, message in (
            ([], "nonempty list"),
            (["replacement"], "missing from fixture.splits"),
            (["test-group", "unused"], "declared group IDs have no records"),
            (["test-group", "test-group"], "declared more than once"),
            ([2], "nonempty string"),
        ):
            with self.subTest(groups=groups):
                changed = deepcopy(self.fixture)
                changed["splits"]["test"] = groups
                with self.assertRaisesRegex(ValueError, message):
                    transform_fixture(changed)

    def test_rejects_invalid_fixtures_labels_and_ids(self):
        for changed, message in (
            (dict(self.fixture, data_kind="real"), "data_kind must be 'synthetic'"),
            (dict(self.fixture, extra=True), "fixture must have exactly these fields"),
            (dict(self.fixture, splits={"train": ["train-group"]}), "fixture.splits must have exactly"),
            (dict(self.fixture, records=[]), "fixture.records must be a nonempty list"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    transform_fixture(changed)
        for field, value, message in (
            ("record_id", " ", "nonempty string"),
            ("group_id", False, "nonempty string"),
            ("label", True, "integer 0 or 1"),
            ("label", 2, "integer 0 or 1"),
        ):
            with self.subTest(field=field, value=value):
                changed = deepcopy(self.fixture)
                changed["records"][0][field] = value
                with self.assertRaisesRegex(ValueError, message):
                    transform_fixture(changed)

    def test_json_loader_rejects_invalid_documents(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            with self.assertRaises(FileNotFoundError):
                load_fixture(path)
            for raw, message in (
                (b'{"records":', "Expecting value"),
                (b'{"group_id":"a","group_id":"b"}', "duplicate JSON key"),
                (b'{"pixels":NaN}', "invalid JSON constant"),
                (b'{"pixels":Infinity}', "invalid JSON constant"),
                (b'\xff', "invalid start byte"),
            ):
                with self.subTest(message=message):
                    path.write_bytes(raw)
                    with self.assertRaisesRegex(ValueError, message):
                        load_fixture(path)
