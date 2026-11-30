"""Schema contract validator for synthetic image input records (Chapter 13: The tf.data API)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SEED = 42
MAX_RECORDS = 32
IMAGE_HEIGHT = 4
IMAGE_WIDTH = 4
PIXEL_MIN = 0
PIXEL_MAX = 255
VALID_LABELS = (0, 1)
REQUIRED_FIELDS = ("record_id", "group_id", "pixels", "label")
FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.json"

SPLIT_GROUPS: Dict[str, Tuple[str, ...]] = {
    "train": ("g1",),
    "val": ("g2",),
    "test": ("g3",),
}


def load_fixture(fixture_path: Path | str = FIXTURE_PATH) -> Dict[str, Any]:
    """Load the synthetic image fixture JSON file without dropping any record."""
    path = Path(fixture_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError("Fixture payload must be a JSON object containing a 'records' list.")
    if len(payload["records"]) > MAX_RECORDS:
        raise ValueError(f"Fixture exceeds bounded CPU smoke cap ({MAX_RECORDS} records).")
    return payload


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_non_empty_text(value: Any, field: str) -> Optional[str]:
    if value is None:
        return f"missing {field}"
    if not isinstance(value, str):
        return f"malformed text for {field}: expected str, got {type(value).__name__}"
    if not value.strip():
        return f"empty text for {field}: must be non-empty string"
    return None


def _validate_pixels(pixels: Any) -> Optional[str]:
    if pixels is None:
        return "missing pixels tensor"
    if not isinstance(pixels, list):
        return f"malformed tensor for pixels: expected 2D list, got {type(pixels).__name__}"
    if len(pixels) != IMAGE_HEIGHT:
        return f"malformed tensor shape for pixels: expected {IMAGE_HEIGHT} rows, got {len(pixels)}"
    for row_idx, row in enumerate(pixels):
        if not isinstance(row, list) or len(row) != IMAGE_WIDTH:
            actual_len = len(row) if isinstance(row, list) else type(row).__name__
            return (
                f"malformed tensor shape at row {row_idx}: "
                f"expected list of length {IMAGE_WIDTH}, got {actual_len}"
            )
        for col_idx, val in enumerate(row):
            if not _is_strict_int(val):
                return (
                    f"malformed numeric pixel at ({row_idx}, {col_idx}): "
                    f"expected int, got {type(val).__name__}"
                )
            if val < PIXEL_MIN or val > PIXEL_MAX:
                return (
                    f"out-of-range pixel at ({row_idx}, {col_idx}): "
                    f"expected [{PIXEL_MIN}, {PIXEL_MAX}], got {val}"
                )
    return None


def _validate_label(label: Any) -> Optional[str]:
    if label is None:
        return "missing label"
    if not _is_strict_int(label):
        return f"malformed numeric label: expected int in {VALID_LABELS}, got {type(label).__name__}"
    if label not in VALID_LABELS:
        return f"invalid label value: expected one of {VALID_LABELS}, got {label}"
    return None


def validate_records(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """
    Validate image input records against (record_id, group_id, pixels, label).

    Never silently drops records: inspects every record and collects all failures
    with record_id, field, and reason.
    """
    if not isinstance(records, (list, tuple)):
        raise ValueError("records must be a sequence of record mappings.")
    if len(records) > MAX_RECORDS:
        raise ValueError(f"Record count {len(records)} exceeds bounded smoke limit {MAX_RECORDS}.")

    errors: List[Dict[str, Any]] = []
    seen_record_ids: set[str] = set()
    passed_record_ids: List[str] = []
    failed_indices: set[int] = set()

    for idx, record in enumerate(records):
        if not isinstance(record, Mapping):
            failed_indices.add(idx)
            errors.append(
                {
                    "record_index": idx,
                    "record_id": None,
                    "field": "<record>",
                    "reason": f"malformed record: expected mapping, got {type(record).__name__}",
                }
            )
            continue

        raw_id = record.get("record_id")
        reported_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else None

        # 1. record_id check
        id_err = _validate_non_empty_text(raw_id, "record_id")
        if id_err is not None:
            failed_indices.add(idx)
            errors.append(
                {
                    "record_index": idx,
                    "record_id": reported_id,
                    "field": "record_id",
                    "reason": id_err,
                }
            )
        else:
            norm_id = raw_id.strip()
            if norm_id in seen_record_ids:
                failed_indices.add(idx)
                errors.append(
                    {
                        "record_index": idx,
                        "record_id": norm_id,
                        "field": "record_id",
                        "reason": f"duplicate record_id '{norm_id}'",
                    }
                )
            else:
                seen_record_ids.add(norm_id)

        # 2. group_id check
        grp_err = _validate_non_empty_text(record.get("group_id"), "group_id")
        if grp_err is not None:
            failed_indices.add(idx)
            errors.append(
                {
                    "record_index": idx,
                    "record_id": reported_id,
                    "field": "group_id",
                    "reason": grp_err,
                }
            )

        # 3. pixels check
        pix_err = _validate_pixels(record.get("pixels"))
        if pix_err is not None:
            failed_indices.add(idx)
            errors.append(
                {
                    "record_index": idx,
                    "record_id": reported_id,
                    "field": "pixels",
                    "reason": pix_err,
                }
            )

        # 4. label check
        lbl_err = _validate_label(record.get("label"))
        if lbl_err is not None:
            failed_indices.add(idx)
            errors.append(
                {
                    "record_index": idx,
                    "record_id": reported_id,
                    "field": "label",
                    "reason": lbl_err,
                }
            )

        if idx not in failed_indices and reported_id is not None:
            passed_record_ids.append(reported_id)

    return {
        "valid": len(errors) == 0,
        "total_records": len(records),
        "passed_count": len(records) - len(failed_indices),
        "failed_count": len(failed_indices),
        "passed_record_ids": passed_record_ids,
        "errors": errors,
    }


def assert_valid_records(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Validate records and raise ValueError listing all (record_id, field, reason) failures."""
    report = validate_records(records)
    if not report["valid"]:
        details = "; ".join(
            f"record_id={err['record_id']} field={err['field']} reason={err['reason']}"
            for err in report["errors"]
        )
        raise ValueError(f"Schema validation failed ({len(report['errors'])} error(s)): {details}")
    return report


def split_by_group(
    records: Sequence[Mapping[str, Any]],
    split_groups: Mapping[str, Sequence[str]] = SPLIT_GROUPS,
) -> Dict[str, List[Dict[str, Any]]]:
    """Assign validated records into disjoint train/val/test splits by group_id."""
    assert_valid_records(records)
    group_to_split: Dict[str, str] = {}
    for split_name, groups in split_groups.items():
        for grp in groups:
            if grp in group_to_split:
                raise ValueError(f"Overlapping group_id '{grp}' across splits.")
            group_to_split[grp] = split_name

    splits: Dict[str, List[Dict[str, Any]]] = {name: [] for name in split_groups}
    for rec in records:
        grp = rec["group_id"].strip()
        if grp not in group_to_split:
            raise ValueError(f"Undeclared group_id '{grp}' for record_id='{rec['record_id']}'.")
        splits[group_to_split[grp]].append(dict(rec))
    return splits


def batch_iterator(
    records: Sequence[Mapping[str, Any]],
    batch_size: int = 2,
    shuffle: bool = False,
    seed: int = SEED,
) -> List[List[Dict[str, Any]]]:
    """Bounded deterministic CPU batching akin to a tf.data.Dataset pipeline stage."""
    assert_valid_records(records)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    items = [dict(rec) for rec in records]
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(items)
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def run_pipeline(fixture_path: Path | str = FIXTURE_PATH, seed: int = SEED) -> Dict[str, Any]:
    """Run full CPU smoke schema check and deterministic split/batch verification."""
    payload = load_fixture(fixture_path)
    records = payload["records"]
    validation = assert_valid_records(records)
    splits = split_by_group(records)
    train_batches = batch_iterator(splits["train"], batch_size=2, shuffle=True, seed=seed)

    return {
        "task_id": "R33-T031",
        "seed": seed,
        "is_synthetic_smoke_fixture": True,
        "disclaimer": (
            "Pipeline verification only on 6 synthetic 4x4 grayscale images; "
            "not evidence of real-world or clinical performance."
        ),
        "validation": validation,
        "split_record_ids": {
            split_name: [rec["record_id"] for rec in split_recs]
            for split_name, split_recs in splits.items()
        },
        "split_group_ids": {
            split_name: sorted({rec["group_id"] for rec in split_recs})
            for split_name, split_recs in splits.items()
        },
        "train_batch_sizes": [len(b) for b in train_batches],
    }


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
