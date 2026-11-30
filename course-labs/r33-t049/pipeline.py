"""R33-T049: Robustness & Type-Conversion Checks for Chapter 12 Type Conversions.

Bounded offline, CPU-only teaching component using Python standard library only.
Verifies:
1. Valid record-order permutation with stable IDs preserves predictions after ID alignment
   (while refusing to randomize time-ordered data).
2. Explicit type conversion (uint8 [0..255] -> float32 unit [0.0..1.0]) preserves results,
   whereas implicit mixed types, missing fields, shape mismatches, and invalid dtypes fail clearly.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any

IMAGE_HEIGHT = 4
IMAGE_WIDTH = 4
SEED = 42

FIXTURE_DISCLAIMER = (
    "Synthetic 4x4 grayscale CPU smoke fixture for bounded perturbation and type-conversion "
    "verification only; not real dataset observations and does not claim broad adversarial robustness."
)


class TypeConversionError(ValueError):
    """Raised when record schema, pixel dtype, shape, or ordering rules are violated."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_float(value: Any) -> bool:
    return isinstance(value, float) and math.isfinite(value)


def validate_record(record: Any, expected_dtype: str = "uint8") -> dict[str, Any]:
    """Validate a single image record against strict schema, shape, and dtype rules."""
    if not isinstance(record, dict):
        raise TypeConversionError("Record must be a dict")
    for required in ("record_id", "group_id", "pixels"):
        if required not in record:
            raise TypeConversionError(f"Missing required field {required!r}")
    rid = record["record_id"]
    gid = record["group_id"]
    if not isinstance(rid, str) or not rid.strip():
        raise TypeConversionError(f"Invalid record_id: {rid!r}")
    if not isinstance(gid, str) or not gid.strip():
        raise TypeConversionError(f"Record {rid!r}: invalid group_id: {gid!r}")

    pixels = record["pixels"]
    if not isinstance(pixels, list) or len(pixels) != IMAGE_HEIGHT:
        raise TypeConversionError(
            f"Record {rid!r}: shape mismatch, expected {IMAGE_HEIGHT} rows"
        )

    for row in pixels:
        if not isinstance(row, list) or len(row) != IMAGE_WIDTH:
            raise TypeConversionError(
                f"Record {rid!r}: shape mismatch, expected {IMAGE_WIDTH} columns per row"
            )
        for val in row:
            if isinstance(val, bool):
                raise TypeConversionError(f"Record {rid!r}: boolean pixel values are unsupported")
            if expected_dtype == "uint8":
                if not _is_int(val):
                    raise TypeConversionError(
                        f"Record {rid!r}: implicit type mismatch for uint8; got {type(val).__name__}"
                    )
                if val < 0 or val > 255:
                    raise TypeConversionError(f"Record {rid!r}: uint8 pixel {val} out of [0, 255]")
            elif expected_dtype == "float32_unit":
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise TypeConversionError(f"Record {rid!r}: non-finite or non-numeric float32_unit pixel {val!r}")
                if isinstance(val, int):
                    raise TypeConversionError(
                        f"Record {rid!r}: implicit int->float32_unit conversion disallowed; call cast_pixels_to_float32"
                    )
                if float(val) < 0.0 or float(val) > 1.0:
                    raise TypeConversionError(f"Record {rid!r}: float32_unit pixel {val} out of [0.0, 1.0]")
            else:
                raise TypeConversionError(f"Unsupported expected_dtype {expected_dtype!r}")

    return dict(record)


def load_fixture(json_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate the 6-image synthetic 4x4 grayscale fixture."""
    path = Path(json_path) if json_path is not None else Path(__file__).resolve().parent / "fixture.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data.get("records")
    if not isinstance(records, list) or len(records) != 6:
        raise TypeConversionError("Fixture must contain exactly 6 records")
    seen_ids: set[str] = set()
    for rec in records:
        validate_record(rec, expected_dtype="uint8")
        rid = rec["record_id"]
        if rid in seen_ids:
            raise TypeConversionError(f"Duplicate record_id: {rid!r}")
        seen_ids.add(rid)
        if not _is_int(rec.get("label")) or rec["label"] not in (0, 1):
            raise TypeConversionError(f"Invalid label for {rid!r}: {rec.get('label')!r}")
    return data


def build_splits(fixture_data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Split records cleanly by declared group_id."""
    split_groups = fixture_data["split_groups"]
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rec in fixture_data["records"]:
        matched = [name for name, groups in split_groups.items() if rec["group_id"] in groups]
        if len(matched) != 1:
            raise TypeConversionError(f"Ambiguous group split for {rec['record_id']!r}")
        splits[matched[0]].append(dict(rec))
    return splits


def permute_records(
    records: list[dict[str, Any]],
    seed: int = SEED,
    is_time_ordered: bool = False,
) -> list[dict[str, Any]]:
    """Permute unordered image records while preserving stable IDs; refuse time-ordered data."""
    if is_time_ordered:
        raise TypeConversionError("Time-ordered records must not be randomly reordered")
    copied = [dict(r) for r in records]
    rng = random.Random(seed)
    rng.shuffle(copied)
    return copied


def cast_pixels_to_float32(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Explicitly cast validated uint8 [0..255] image records to float32 unit scale [0.0..1.0]."""
    casted: list[dict[str, Any]] = []
    for rec in records:
        validate_record(rec, expected_dtype="uint8")
        new_rec = dict(rec)
        new_rec["pixels"] = [[float(px) / 255.0 for px in row] for row in rec["pixels"]]
        new_rec["dtype"] = "float32_unit"
        casted.append(new_rec)
    return casted


def fit_threshold_classifier(train_records: list[dict[str, Any]]) -> dict[str, float]:
    """Fit midpoint threshold on normalized mean diagonal intensity using train split only."""
    if not train_records:
        raise TypeConversionError("train_records cannot be empty")
    neg_scores: list[float] = []
    pos_scores: list[float] = []
    for rec in train_records:
        validate_record(rec, expected_dtype="uint8")
        diag_mean = sum(rec["pixels"][i][i] / 255.0 for i in range(4)) / 4.0
        if rec["label"] == 0:
            neg_scores.append(diag_mean)
        else:
            pos_scores.append(diag_mean)
    if not neg_scores or not pos_scores:
        raise TypeConversionError("Both classes must appear in train_records")
    threshold = 0.5 * ((sum(neg_scores) / len(neg_scores)) + (sum(pos_scores) / len(pos_scores)))
    return {"diag_threshold": threshold}


def predict_records(
    model: dict[str, float],
    records: list[dict[str, Any]],
    expected_dtype: str = "uint8",
) -> list[dict[str, Any]]:
    """Validate dtype/shape strictly and score records without silent coercion."""
    outputs: list[dict[str, Any]] = []
    scale = 255.0 if expected_dtype == "uint8" else 1.0
    for rec in records:
        validate_record(rec, expected_dtype=expected_dtype)
        diag_score = sum(float(rec["pixels"][i][i]) / scale for i in range(4)) / 4.0
        pred = 1 if diag_score >= model["diag_threshold"] else 0
        outputs.append(
            {
                "record_id": rec["record_id"],
                "diag_score": diag_score,
                "predicted_label": pred,
            }
        )
    return outputs


def align_predictions_by_id(predictions: list[dict[str, Any]]) -> dict[str, int]:
    """Align list of predictions into a deterministic {record_id: predicted_label} mapping."""
    aligned: dict[str, int] = {}
    for item in predictions:
        rid = item["record_id"]
        if rid in aligned:
            raise TypeConversionError(f"Duplicate prediction record_id: {rid!r}")
        aligned[rid] = int(item["predicted_label"])
    return aligned


def run_pipeline() -> dict[str, Any]:
    """Run baseline, permuted-order, and explicit float32-cast evaluations on val+test."""
    fixture = load_fixture()
    splits = build_splits(fixture)
    model = fit_threshold_classifier(splits["train"])
    eval_records = splits["val"] + splits["test"]

    baseline_preds = predict_records(model, eval_records, expected_dtype="uint8")
    permuted_records = permute_records(eval_records, seed=SEED, is_time_ordered=False)
    permuted_preds = predict_records(model, permuted_records, expected_dtype="uint8")
    casted_records = cast_pixels_to_float32(permuted_records)
    casted_preds = predict_records(model, casted_records, expected_dtype="float32_unit")

    return {
        "is_synthetic_pipeline_verification": True,
        "claims_broad_adversarial_robustness": False,
        "disclaimer": FIXTURE_DISCLAIMER,
        "python_version": sys.version.split()[0],
        "model": model,
        "baseline_aligned": align_predictions_by_id(baseline_preds),
        "permuted_aligned": align_predictions_by_id(permuted_preds),
        "casted_aligned": align_predictions_by_id(casted_preds),
        "permuted_input_order": [r["record_id"] for r in permuted_records],
    }
