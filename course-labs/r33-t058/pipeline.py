"""Fit a synthetic regression fixture and report discrepancies by record ID."""

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path


SPLITS = ("train", "validation", "test")
INJECTED_RECORD_ID = "r6"
INJECTED_OFFSET = 1


def _require_keys(value, keys, where):
    if type(value) is not dict or value.keys() != keys:
        raise ValueError(f"{where} must have exactly these fields: {', '.join(sorted(keys))}")


def _require_id(value, where):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{where} must be a nonempty string without surrounding whitespace")


def _partition(fixture):
    _require_keys(fixture, {"data_kind", "fixture_kind", "records", "splits"}, "fixture")
    if fixture["data_kind"] != "synthetic" or fixture["fixture_kind"] != "deterministic_formula":
        raise ValueError("fixture must declare data_kind 'synthetic' and fixture_kind 'deterministic_formula'")
    records = fixture["records"]
    if type(records) is not list or not records:
        raise ValueError("fixture.records must be a nonempty list")

    by_id = {}
    for index, record in enumerate(records):
        where = f"fixture.records[{index}]"
        _require_keys(record, {"record_id", "x1", "x2", "target"}, where)
        record_id = record["record_id"]
        _require_id(record_id, f"{where}.record_id")
        if record_id in by_id:
            raise ValueError(f"duplicate record ID {record_id!r}")
        for field in ("x1", "x2", "target"):
            if type(record[field]) is not int:
                raise ValueError(f"{where}.{field} must be an integer")
        if record["x2"] != 1:
            raise ValueError(f"{where}.x2 must be 1 for the intercept feature")
        by_id[record_id] = record

    _require_keys(fixture["splits"], set(SPLITS), "fixture.splits")
    assigned = set()
    partition = {}
    for split in SPLITS:
        ids = fixture["splits"][split]
        if type(ids) is not list or not ids:
            raise ValueError(f"fixture.splits.{split} must be a nonempty list of record IDs")
        partition[split] = []
        for record_id in ids:
            _require_id(record_id, f"fixture.splits.{split} record ID")
            if record_id not in by_id:
                raise ValueError(f"unknown record ID {record_id!r} in fixture.splits.{split}")
            if record_id in assigned:
                raise ValueError(f"record ID {record_id!r} appears more than once in fixture.splits")
            assigned.add(record_id)
            partition[split].append(by_id[record_id])
    if assigned != by_id.keys():
        raise ValueError(f"missing split assignment for record IDs: {sorted(by_id.keys() - assigned)}")
    return partition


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
    """Read the UTF-8 fixture and validate its records and split membership."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            fixture = json.load(stream, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        _partition(fixture)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    return fixture


def _fit_line(records):
    count = len(records)
    x_sum = sum(row["x1"] for row in records)
    y_sum = sum(row["target"] for row in records)
    xsquared_sum = sum(row["x1"] ** 2 for row in records)
    xy_sum = sum(row["x1"] * row["target"] for row in records)
    denominator = count * xsquared_sum - x_sum**2
    if denominator == 0:
        raise ValueError("training split needs at least two distinct x1 values")
    slope = Fraction(count * xy_sum - x_sum * y_sum, denominator)
    intercept = (y_sum - slope * x_sum) / count
    return slope, intercept


def analyze_fixture(fixture, *, inject_error=False):
    """Fit on training records, predict all splits and report mismatches."""
    if type(inject_error) is not bool:
        raise ValueError("inject_error must be a boolean")
    partition = _partition(fixture)
    if inject_error and not any(row["record_id"] == INJECTED_RECORD_ID for row in partition["test"]):
        raise ValueError(f"error injection requires {INJECTED_RECORD_ID!r} in the test split")
    slope, intercept = _fit_line(partition["train"])
    injected_id = INJECTED_RECORD_ID if inject_error else None

    predictions = []
    for split, records in partition.items():
        for row in records:
            record_id = row["record_id"]
            predicted = round(slope * row["x1"] + intercept * row["x2"])
            if record_id == injected_id:
                predicted += INJECTED_OFFSET
            predictions.append({
                "record_id": record_id,
                "split": split,
                "expected": row["target"],
                "predicted": predicted,
            })

    errors = [
        dict(row, reason_category=(
            "injected_prediction_offset" if row["record_id"] == injected_id else "baseline_mismatch"
        ))
        for row in predictions
        if row["predicted"] != row["expected"]
    ]
    errors_by_split = Counter(row["split"] for row in errors)
    return {
        "data_kind": "synthetic",
        "model": {"slope": str(slope), "intercept": str(intercept)},
        "predictions": predictions,
        "report": {
            "evaluated_count": len(predictions),
            "correct_count": len(predictions) - len(errors),
            "error_count": len(errors),
            "error_counts_by_split": {split: errors_by_split[split] for split in SPLITS},
            "error_counts_by_reason": dict(Counter(row["reason_category"] for row in errors)),
            "errors": errors,
        },
    }
