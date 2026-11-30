"""Run a small image classifier while retaining the input records' stable IDs."""

from fractions import Fraction
import json
from pathlib import Path


IMAGE_SIZE = 4
PIXEL_MAX = 255
SPLIT_NAMES = ("train", "validation", "test")


def _require_keys(value, keys, where):
    if type(value) is not dict or value.keys() != keys:
        raise ValueError(f"{where} must have exactly these fields: {', '.join(sorted(keys))}")


def _require_id(value, where):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{where} must be a nonempty string without surrounding whitespace")


def _validate_pixels(pixels, where):
    if type(pixels) is not list or len(pixels) != IMAGE_SIZE:
        raise ValueError(f"{where} must have exactly {IMAGE_SIZE} rows")
    for row_index, row in enumerate(pixels):
        if type(row) is not list or len(row) != IMAGE_SIZE:
            raise ValueError(f"{where}[{row_index}] must have exactly {IMAGE_SIZE} pixels")
        for column_index, pixel in enumerate(row):
            if type(pixel) is not int or not 0 <= pixel <= PIXEL_MAX:
                raise ValueError(
                    f"{where}[{row_index}][{column_index}] must be an integer in [0, {PIXEL_MAX}]"
                )


def _validate_fixture(fixture):
    _require_keys(fixture, {"data_kind", "splits", "records"}, "fixture")
    if fixture["data_kind"] != "synthetic":
        raise ValueError("fixture.data_kind must be 'synthetic'")

    splits = fixture["splits"]
    _require_keys(splits, set(SPLIT_NAMES), "fixture.splits")
    split_by_group = {}
    for split in SPLIT_NAMES:
        group_ids = splits[split]
        if type(group_ids) is not list or not group_ids:
            raise ValueError(f"fixture.splits.{split} must be a nonempty list of group IDs")
        for group_id in group_ids:
            _require_id(group_id, f"fixture.splits.{split} group ID")
            if group_id in split_by_group:
                raise ValueError(f"group ID {group_id!r} appears more than once in fixture.splits")
            split_by_group[group_id] = split

    records = fixture["records"]
    if type(records) is not list or not records:
        raise ValueError("fixture.records must be a nonempty list")
    record_ids = set()
    used_groups = set()
    for index, record in enumerate(records):
        where = f"fixture.records[{index}]"
        _require_keys(record, {"record_id", "group_id", "pixels", "label"}, where)
        record_id, group_id = record["record_id"], record["group_id"]
        _require_id(record_id, f"{where}.record_id")
        _require_id(group_id, f"{where}.group_id")
        if record_id in record_ids:
            raise ValueError(f"duplicate record ID {record_id!r}")
        if group_id not in split_by_group:
            raise ValueError(f"group ID {group_id!r} is missing from fixture.splits")
        _validate_pixels(record["pixels"], f"{where}.pixels")
        if type(record["label"]) is not int or record["label"] not in (0, 1):
            raise ValueError(f"{where}.label must be the integer 0 or 1")
        record_ids.add(record_id)
        used_groups.add(group_id)
    if used_groups != split_by_group.keys():
        raise ValueError(f"declared group IDs have no records: {sorted(split_by_group.keys() - used_groups)}")
    return split_by_group


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant {value!r}")


def load_fixture(path):
    """Read UTF-8 JSON and validate its records and group assignments."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            fixture = json.load(stream, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        _validate_fixture(fixture)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    return fixture


def predict_fixture(fixture):
    """Fit on training groups and return ID-tagged predictions in input order."""
    split_by_group = _validate_fixture(fixture)
    scored_records = []
    training_scores = {0: [], 1: []}
    for record in fixture["records"]:
        split = split_by_group[record["group_id"]]
        diagonal_sum = sum(record["pixels"][index][index] for index in range(IMAGE_SIZE))
        scored_records.append((record["record_id"], split, diagonal_sum))
        if split == "train":
            training_scores[record["label"]].append(diagonal_sum)

    if not all(training_scores.values()):
        raise ValueError("training split must contain both labels")
    mean0, mean1 = (
        Fraction(sum(scores), len(scores)) for scores in training_scores.values()
    )
    if mean0 == mean1:
        raise ValueError("training label means must differ on the main-diagonal sum")

    return [
        {
            "record_id": record_id,
            "split": split,
            "predicted_label": int(abs(diagonal_sum - mean1) < abs(diagonal_sum - mean0)),
        }
        for record_id, split, diagonal_sum in scored_records
    ]
