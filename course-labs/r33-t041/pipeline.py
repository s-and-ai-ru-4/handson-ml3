"""R33-T041: Time-series schema validator and chronological splitter.

Validates required fields (record_id, timestamp, value), reports every
failure with (record_id, field, reason) without silently dropping records,
and produces explicit non-shuffled train/validation/test splits.
"""

from dataclasses import dataclass
from datetime import datetime
import math
from numbers import Real
import re
from typing import Any

REQUIRED_FIELDS = ("record_id", "timestamp", "value")
ISO_TIMESTAMP_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?$"
)


@dataclass(frozen=True)
class ValidationFailure:
    """Single field-level schema violation for an input record."""

    index: int
    record_id: str
    field: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "record_id": self.record_id,
            "field": self.field,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ValidationReport:
    """Aggregate schema-validation result preserving every input record."""

    is_valid: bool
    total_records: int
    valid_count: int
    failed_count: int
    failures: tuple[ValidationFailure, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "total_records": self.total_records,
            "valid_count": self.valid_count,
            "failed_count": self.failed_count,
            "failures": [failure.to_dict() for failure in self.failures],
        }


class ContractValidationError(ValueError):
    """Raised when one or more records violate the time-series contract."""

    def __init__(self, report: ValidationReport):
        self.report = report
        summary = "; ".join(
            f"[{f.record_id}] {f.field}: {f.reason}" for f in report.failures
        )
        super().__init__(f"Schema validation failed: {summary}")


def _extract_record_label(record: Any, index: int) -> str:
    """Return record_id when usable, or an explicit placeholder for reporting."""
    if isinstance(record, dict):
        raw_id = record.get("record_id")
        if isinstance(raw_id, str) and raw_id.strip():
            return raw_id.strip()
    return f"<missing-id@index:{index}>"


def _validate_record_id(
    record: dict[str, Any],
    index: int,
    seen_ids: dict[str, int],
) -> tuple[str, list[ValidationFailure]]:
    """Validate presence, format, and uniqueness of record_id."""
    failures: list[ValidationFailure] = []
    label = _extract_record_label(record, index)

    if "record_id" not in record or record["record_id"] is None:
        failures.append(
            ValidationFailure(
                index=index,
                record_id=label,
                field="record_id",
                reason="missing record_id",
            )
        )
        return label, failures

    raw_id = record["record_id"]
    if not isinstance(raw_id, str) or not raw_id.strip():
        failures.append(
            ValidationFailure(
                index=index,
                record_id=label,
                field="record_id",
                reason="record_id must be a non-empty string",
            )
        )
        return label, failures

    normalized = raw_id.strip()
    if normalized in seen_ids:
        failures.append(
            ValidationFailure(
                index=index,
                record_id=normalized,
                field="record_id",
                reason=f"duplicate record_id (already seen at index {seen_ids[normalized]})",
            )
        )
    else:
        seen_ids[normalized] = index

    return normalized, failures


def _validate_timestamp(
    record: dict[str, Any],
    index: int,
    record_label: str,
    prev_timestamp: datetime | None,
) -> tuple[datetime | None, list[ValidationFailure]]:
    """Validate ISO-8601 timestamp format and strict chronological ordering."""
    failures: list[ValidationFailure] = []

    if "timestamp" not in record or record["timestamp"] is None:
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="timestamp",
                reason="missing timestamp",
            )
        )
        return prev_timestamp, failures

    raw_ts = record["timestamp"]
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="timestamp",
                reason=f"malformed timestamp ({type(raw_ts).__name__}): expected ISO-8601 date string",
            )
        )
        return prev_timestamp, failures

    ts_text = raw_ts.strip()
    if not ISO_TIMESTAMP_RE.match(ts_text):
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="timestamp",
                reason=f"malformed timestamp text '{ts_text}': expected YYYY-MM-DD or ISO-8601 datetime",
            )
        )
        return prev_timestamp, failures

    try:
        parsed = datetime.fromisoformat(ts_text.replace("Z", "+00:00"))
    except ValueError as exc:
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="timestamp",
                reason=f"invalid calendar timestamp '{ts_text}': {exc}",
            )
        )
        return prev_timestamp, failures

    try:
        if prev_timestamp is not None and parsed <= prev_timestamp:
            failures.append(
                ValidationFailure(
                    index=index,
                    record_id=record_label,
                    field="timestamp",
                    reason=(
                        f"out-of-order or duplicate timestamp '{ts_text}' "
                        f"following '{prev_timestamp.isoformat()}'"
                    ),
                )
            )
            return prev_timestamp, failures
    except TypeError as exc:
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="timestamp",
                reason=f"incompatible timezone-aware/naive timestamp '{ts_text}': {exc}",
            )
        )
        return prev_timestamp, failures

    return parsed, failures


def _validate_value(
    record: dict[str, Any],
    index: int,
    record_label: str,
) -> list[ValidationFailure]:
    """Validate that value is a finite scalar number (rejecting text, bool, and tensor/list)."""
    failures: list[ValidationFailure] = []

    if "value" not in record or record["value"] is None:
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="value",
                reason="missing value",
            )
        )
        return failures

    raw_val = record["value"]
    if isinstance(raw_val, bool):
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="value",
                reason="malformed numeric value (bool): boolean is not accepted",
            )
        )
        return failures

    if isinstance(raw_val, (list, tuple, dict, set)):
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="value",
                reason=f"malformed tensor/container value ({type(raw_val).__name__}): expected scalar number",
            )
        )
        return failures

    if isinstance(raw_val, str):
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="value",
                reason=f"malformed text value '{raw_val}': expected numeric scalar, not string",
            )
        )
        return failures

    if not isinstance(raw_val, Real):
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="value",
                reason=f"malformed value ({type(raw_val).__name__}): expected finite real number",
            )
        )
        return failures

    if not math.isfinite(float(raw_val)):
        failures.append(
            ValidationFailure(
                index=index,
                record_id=record_label,
                field="value",
                reason=f"non-finite numeric value '{raw_val}': NaN and Inf are rejected",
            )
        )

    return failures


def validate_time_series_records(records: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> ValidationReport:
    """Validate every record in order and report all failures without silently dropping rows."""
    if not isinstance(records, (list, tuple)) or len(records) == 0:
        empty_failure = ValidationFailure(
            index=-1,
            record_id="<dataset>",
            field="records",
            reason="records must be a non-empty list or tuple",
        )
        return ValidationReport(
            is_valid=False,
            total_records=0,
            valid_count=0,
            failed_count=1,
            failures=(empty_failure,),
        )

    seen_ids: dict[str, int] = {}
    prev_timestamp: datetime | None = None
    all_failures: list[ValidationFailure] = []
    failed_indices: set[int] = set()

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            all_failures.append(
                ValidationFailure(
                    index=index,
                    record_id=f"<invalid-row@index:{index}>",
                    field="record",
                    reason=f"malformed record ({type(record).__name__}): expected dictionary",
                )
            )
            failed_indices.add(index)
            continue

        record_label, id_failures = _validate_record_id(record, index, seen_ids)
        prev_timestamp, ts_failures = _validate_timestamp(
            record, index, record_label, prev_timestamp
        )
        val_failures = _validate_value(record, index, record_label)

        row_failures = id_failures + ts_failures + val_failures
        if row_failures:
            failed_indices.add(index)
            all_failures.extend(row_failures)

    total = len(records)
    failed_count = len(failed_indices)
    return ValidationReport(
        is_valid=len(all_failures) == 0,
        total_records=total,
        valid_count=total - failed_count,
        failed_count=failed_count,
        failures=tuple(all_failures),
    )


def split_time_series(
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    train_size: int = 6,
    validation_size: int = 2,
    test_size: int = 2,
    shuffle: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    """Validate time-series records and split chronologically without shuffling."""
    if shuffle:
        raise ValueError("Shuffling is forbidden for chronological time-series splits")

    for name, count in (
        ("train_size", train_size),
        ("validation_size", validation_size),
        ("test_size", test_size),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError(f"{name} must be a positive integer")

    report = validate_time_series_records(records)
    if not report.is_valid:
        raise ContractValidationError(report)

    expected_total = train_size + validation_size + test_size
    if len(records) != expected_total:
        raise ValueError(
            f"Expected {expected_total} records for {train_size}/{validation_size}/{test_size} split, "
            f"got {len(records)}"
        )

    train_end = train_size
    val_end = train_size + validation_size
    return {
        "train": [dict(row) for row in records[:train_end]],
        "validation": [dict(row) for row in records[train_end:val_end]],
        "test": [dict(row) for row in records[val_end:]],
    }


def summarize_splits(splits: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Return explicit IDs, timestamps, values, and counts per split."""
    return {
        split_name: {
            "count": len(rows),
            "record_ids": [row["record_id"] for row in rows],
            "timestamps": [row["timestamp"] for row in rows],
            "values": [row["value"] for row in rows],
        }
        for split_name, rows in splits.items()
    }


if __name__ == "__main__":
    from fixture import RECORDS

    report = validate_time_series_records(RECORDS)
    splits = split_time_series(RECORDS)
    summary = summarize_splits(splits)
    print("Validation valid:", report.is_valid, f"({report.valid_count}/{report.total_records})")
    for name, info in summary.items():
        print(f"{name}: ids={info['record_ids']} values={info['values']}")
