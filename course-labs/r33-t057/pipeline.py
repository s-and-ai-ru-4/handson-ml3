"""Reconstruct a small image pipeline from validated configuration and fixture data."""

from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory


SCHEMA_VERSION = 1
IMAGE_SIZE = 4
PIXEL_MAX = 255
SPLIT_NAMES = ("train", "validation", "test")
COORDINATES = {(row, column) for row in range(IMAGE_SIZE) for column in range(IMAGE_SIZE)}


def _require_keys(value, keys, where):
    if type(value) is not dict or value.keys() != keys:
        raise ValueError(f"{where} must have exactly these fields: {', '.join(sorted(keys))}")


def _integer(value, minimum, maximum, where):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{where} must be an integer in [{minimum}, {maximum}]")


def _identifier(value, where):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{where} must be a nonempty string without surrounding whitespace")


def _id_set(values, where):
    if type(values) is not list or not values:
        raise ValueError(f"{where} must be a nonempty list of group IDs")
    for value in values:
        _identifier(value, f"{where} group ID")
    unique = set(values)
    if len(unique) != len(values):
        raise ValueError(f"{where} has duplicate group IDs")
    return unique


def _validate_pixels(pixels, where):
    if type(pixels) is not list or len(pixels) != IMAGE_SIZE:
        raise ValueError(f"{where} must have {IMAGE_SIZE} rows")
    for index, row in enumerate(pixels):
        if type(row) is not list or len(row) != IMAGE_SIZE:
            raise ValueError(f"{where}[{index}] must have {IMAGE_SIZE} pixels")
        for column, pixel in enumerate(row):
            _integer(pixel, 0, PIXEL_MAX, f"{where}[{index}][{column}]")


def _validate_config(config):
    _require_keys(
        config,
        {"schema_version", "random_seed", "input_shape", "feature_order", "split_ids", "algorithm"},
        "config",
    )
    version = config["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(f"unsupported config.schema_version {version!r}; expected {SCHEMA_VERSION}")
    _integer(config["random_seed"], 0, 2**32 - 1, "config.random_seed")
    shape = config["input_shape"]
    if (type(shape) is not list or len(shape) != 2
            or any(type(size) is not int or size != IMAGE_SIZE for size in shape)):
        raise ValueError(f"config.input_shape must be [{IMAGE_SIZE}, {IMAGE_SIZE}]")

    order = config["feature_order"]
    if type(order) is not list or len(order) != len(COORDINATES):
        raise ValueError("config.feature_order must list all 16 pixel coordinates")
    for index, pair in enumerate(order):
        where = f"config.feature_order[{index}]"
        if type(pair) is not list or len(pair) != 2:
            raise ValueError(f"{where} must be a [row, column] pair")
        _integer(pair[0], 0, IMAGE_SIZE - 1, f"{where} row")
        _integer(pair[1], 0, IMAGE_SIZE - 1, f"{where} column")
    if {tuple(pair) for pair in order} != COORDINATES:
        raise ValueError("config.feature_order must contain each coordinate exactly once")

    split_ids = config["split_ids"]
    _require_keys(split_ids, set(SPLIT_NAMES), "config.split_ids")
    seen = set()
    for split in SPLIT_NAMES:
        groups = _id_set(split_ids[split], f"config.split_ids.{split}")
        if seen & groups:
            raise ValueError(f"group IDs occur in multiple splits: {sorted(seen & groups)}")
        seen.update(groups)

    algorithm = config["algorithm"]
    _require_keys(algorithm, {"name", "min_mean_gap", "midpoint_tie_label"}, "config.algorithm")
    if algorithm["name"] != "max_mean_gap":
        raise ValueError("config.algorithm.name must be 'max_mean_gap'")
    _integer(algorithm["min_mean_gap"], 1, PIXEL_MAX, "config.algorithm.min_mean_gap")
    _integer(algorithm["midpoint_tie_label"], 0, 1, "config.algorithm.midpoint_tie_label")


def _validate_fixture(fixture):
    _require_keys(fixture, {"data_kind", "group_ids", "records"}, "fixture")
    if fixture["data_kind"] != "synthetic":
        raise ValueError("fixture.data_kind must be 'synthetic'")
    groups = _id_set(fixture["group_ids"], "fixture.group_ids")
    records = fixture["records"]
    if type(records) is not list or not records:
        raise ValueError("fixture.records must be a nonempty list")
    record_ids = set()
    used_groups = set()
    for index, record in enumerate(records):
        where = f"fixture.records[{index}]"
        _require_keys(record, {"record_id", "group_id", "pixels", "label"}, where)
        record_id, group_id = record["record_id"], record["group_id"]
        _identifier(record_id, f"{where}.record_id")
        _identifier(group_id, f"{where}.group_id")
        if record_id in record_ids:
            raise ValueError(f"duplicate record ID {record_id!r}")
        if group_id not in groups:
            raise ValueError(f"group ID {group_id!r} is missing from fixture.group_ids")
        _validate_pixels(record["pixels"], f"{where}.pixels")
        _integer(record["label"], 0, 1, f"{where}.label")
        record_ids.add(record_id)
        used_groups.add(group_id)
    if groups != used_groups:
        raise ValueError(f"declared fixture group IDs have no records: {sorted(groups - used_groups)}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant {value!r}")


def _load_json(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def load_config(path):
    """Read UTF-8 JSON and validate the versioned configuration."""
    config = _load_json(path)
    _validate_config(config)
    return config


def save_config(config, path):
    """Validate and atomically save the configuration as UTF-8 JSON."""
    _validate_config(config)
    destination = Path(path)
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "config.json"
        temporary.write_text(
            json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temporary.replace(destination)


def load_fixture(path):
    """Read UTF-8 JSON and validate the fixture records and group declarations."""
    fixture = _load_json(path)
    _validate_fixture(fixture)
    return fixture


@dataclass(frozen=True)
class Classifier:
    """Predict with one selected pixel and an exact decision threshold."""

    feature: tuple
    midpoint: Fraction
    bright_label: int
    midpoint_tie_label: int

    def predict(self, pixels):
        """Return a class label for one 4×4 image."""
        _validate_pixels(pixels, "input pixels")
        row, column = self.feature
        value = pixels[row][column]
        if value == self.midpoint:
            return self.midpoint_tie_label
        if value > self.midpoint:
            return self.bright_label
        return 1 - self.bright_label


def _fit_classifier(records, config):
    by_label = {
        label: [record["pixels"] for record in records if record["label"] == label]
        for label in (0, 1)
    }
    if not all(by_label.values()):
        raise ValueError("training split must contain both labels")

    candidates = []
    for row, column in config["feature_order"]:
        black_mean, diagonal_mean = (
            Fraction(sum(image[row][column] for image in images), len(images))
            for images in by_label.values()
        )
        gap = diagonal_mean - black_mean
        midpoint = (diagonal_mean + black_mean) / 2
        candidates.append((abs(gap), (row, column), midpoint, int(gap > 0)))

    settings = config["algorithm"]
    best_gap = max(candidate[0] for candidate in candidates)
    if best_gap < settings["min_mean_gap"]:
        raise ValueError("training data does not meet config.algorithm.min_mean_gap")
    best = [candidate for candidate in candidates if candidate[0] == best_gap]
    rng = random.Random(config["random_seed"])
    _, feature, midpoint, bright_label = best[int(rng.random() * len(best))]
    return Classifier(feature, midpoint, bright_label, settings["midpoint_tie_label"])


def reconstruct(config, fixture):
    """Return splits ordered by record ID and a classifier fitted on the train split."""
    _validate_config(config)
    _validate_fixture(fixture)
    split_by_group = {
        group_id: split
        for split in SPLIT_NAMES
        for group_id in config["split_ids"][split]
    }
    declared = set(fixture["group_ids"])
    if split_by_group.keys() != declared:
        missing = sorted(declared - split_by_group.keys())
        unknown = sorted(split_by_group.keys() - declared)
        raise ValueError(f"config.split_ids must cover fixture groups; missing {missing}, unknown {unknown}")

    splits = {split: [] for split in SPLIT_NAMES}
    for record in sorted(fixture["records"], key=lambda entry: entry["record_id"]):
        splits[split_by_group[record["group_id"]]].append(record)
    return splits, _fit_classifier(splits["train"], config)
