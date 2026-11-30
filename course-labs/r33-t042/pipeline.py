
"""
R33-T042: Deterministic split manifest.

Creates reproducible train, validation and test splits.
Prevents record, group and user leakage.
Preserves strict chronological ordering for time-series data.
"""

import json
import math
import random
from numbers import Real
from pathlib import Path


SPLITS = ("train", "validation", "test")


def _validate_records(records):
    """Validate record IDs and timestamp consistency."""

    if not records:
        raise ValueError("Records cannot be empty")

    ids = []

    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Every record must be a dictionary")

        if "record_id" not in record:
            raise ValueError("Every record needs a record_id")

        record_id = record["record_id"]
        if record_id is None or (isinstance(record_id, str) and not record_id.strip()):
            raise ValueError("Every record needs a non-empty record_id")

        ids.append(record_id)

    try:
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate record IDs detected")
    except TypeError as exc:
        raise ValueError("Record IDs must be hashable") from exc

    has_timestamp = ["timestamp" in r for r in records]

    if any(has_timestamp) and not all(has_timestamp):
        raise ValueError(
            "Every time-series record needs a timestamp"
        )

    if all(has_timestamp):
        timestamps = [r["timestamp"] for r in records]

        if any(value is None for value in timestamps):
            raise ValueError("Timestamps cannot be missing or None")

        for value in timestamps:
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Timestamps must be finite")

        try:
            sorted(timestamps)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Timestamps must be mutually comparable"
            ) from exc

    return ids, all(has_timestamp)


def _build_units(records):
    """Keep connected group and user records together."""

    parent = list(range(len(records)))

    def find(index):
        if parent[index] != index:
            parent[index] = find(parent[index])
        return parent[index]

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    for field in ("group_id", "user_id"):
        owners = {}

        for index, record in enumerate(records):
            value = record.get(field)

            if value is None:
                continue

            try:
                if value in owners:
                    union(index, owners[value])
                else:
                    owners[value] = index
            except TypeError as exc:
                raise ValueError(
                    f"{field} values must be hashable"
                ) from exc

    units = {}

    for index, record in enumerate(records):
        root = find(index)
        units.setdefault(root, []).append(record)

    return list(units.values())


def _validate_ratios(train_ratio, validation_ratio):
    """Check that split ratios are valid finite numbers."""

    for name, ratio in (
        ("train_ratio", train_ratio),
        ("validation_ratio", validation_ratio),
    ):
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, Real)
            or not math.isfinite(ratio)
            or not 0 < ratio < 1
        ):
            raise ValueError(f"Invalid {name}")

    if train_ratio + validation_ratio >= 1:
        raise ValueError("Ratios must leave room for test data")


def create_split_manifest(
    records,
    seed=42,
    train_ratio=0.5,
    validation_ratio=0.25,
):
    """Create a deterministic train/validation/test manifest."""

    _validate_ratios(train_ratio, validation_ratio)

    _, has_timestamp = _validate_records(records)

    units = _build_units(records)

    if has_timestamp:
        # Sort records inside each group.
        for unit in units:
            try:
                unit.sort(key=lambda r: r["timestamp"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "Invalid timestamp ordering"
                ) from exc

        # Sort groups by their earliest timestamp.
        try:
            units.sort(
                key=lambda unit: unit[0]["timestamp"]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Timestamps must be mutually comparable"
            ) from exc

        # Separate groups must have strictly non-overlapping ranges.
        for previous, current in zip(units, units[1:]):
            previous_max = max(
                r["timestamp"] for r in previous
            )
            current_min = min(
                r["timestamp"] for r in current
            )

            if previous_max >= current_min:
                raise ValueError(
                    "Group time ranges overlap or touch; "
                    "safe chronological splitting is not possible"
                )

    else:
        random.Random(seed).shuffle(units)

    total = len(records)

    train_limit = total * train_ratio
    validation_limit = total * (
        train_ratio + validation_ratio
    )

    splits = {
        "train": [],
        "validation": [],
        "test": [],
    }

    count = 0

    for unit in units:
        if count < train_limit:
            split = "train"
        elif count < validation_limit:
            split = "validation"
        else:
            split = "test"

        splits[split].extend(unit)
        count += len(unit)

    manifest = {
        split: [
            record["record_id"]
            for record in split_records
        ]
        for split, split_records in splits.items()
    }

    validate_manifest(records, manifest)

    return manifest


def validate_manifest(records, manifest):
    """Validate completeness, isolation and chronological ordering."""

    ids, has_timestamp = _validate_records(records)

    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a dictionary")

    if set(manifest) != set(SPLITS):
        raise ValueError(
            "Manifest must contain train, validation and test"
        )

    for split in SPLITS:
        if not isinstance(manifest[split], (list, tuple)):
            raise ValueError(
                f"{split} must contain a list of record IDs"
            )

    expected_ids = set(ids)

    all_ids = [
        record_id
        for split in SPLITS
        for record_id in manifest[split]
    ]

    try:
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Overlapping record IDs detected")

        if set(all_ids) != expected_ids:
            raise ValueError("Missing or unexpected record IDs")
    except TypeError as exc:
        raise ValueError("Manifest record IDs must be hashable") from exc

    records_by_id = {
        record["record_id"]: record
        for record in records
    }

    # Verify group and user isolation.
    for field in ("group_id", "user_id"):
        owner_split = {}

        for split in SPLITS:
            for record_id in manifest[split]:
                value = records_by_id[record_id].get(field)

                if value is None:
                    continue

                try:
                    if (
                        value in owner_split
                        and owner_split[value] != split
                    ):
                        raise ValueError(
                            f"{field} leakage detected: {value}"
                        )

                    owner_split[value] = split

                except TypeError as exc:
                    raise ValueError(
                        f"{field} values must be hashable"
                    ) from exc

    # Verify strict chronological ordering.
    if has_timestamp:
        previous_max = None

        for split in SPLITS:
            times = [
                records_by_id[record_id]["timestamp"]
                for record_id in manifest[split]
            ]

            try:
                if times != sorted(times):
                    raise ValueError(
                        "Time-series split is not chronological"
                    )

                if times:
                    current_min = min(times)
                    current_max = max(times)

                    if (
                        previous_max is not None
                        and current_min <= previous_max
                    ):
                        raise ValueError(
                            "Chronological leakage detected"
                        )

                    previous_max = current_max

            except (TypeError, ValueError) as exc:
                if isinstance(exc, ValueError) and str(exc) in (
                    "Time-series split is not chronological",
                    "Chronological leakage detected",
                ):
                    raise

                raise ValueError(
                    "Invalid chronological ordering"
                ) from exc


def write_split_manifest(
    records,
    output_path,
    seed=42,
    train_ratio=0.5,
    validation_ratio=0.25,
):
    """Build a deterministic split manifest and write exact record IDs as JSON."""
    manifest = create_split_manifest(
        records,
        seed=seed,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    from fixture import RECORDS

    result = create_split_manifest(RECORDS, seed=42)

    print("Deterministic split manifest:")

    for split, record_ids in result.items():
        print(f"{split}: {record_ids}")
