"""R33-T048: Error-analysis report for Chapter 2 Experimenting with Attribute Combinations.

Bounded offline, CPU-only teaching component using Python standard library only.
Evaluates a deterministic formula fixture (target = 2*x1 + 1, x2 = 1) and builds
a structured error-analysis report with aggregate counts matching detailed rows.
"""

from __future__ import annotations

import csv
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SEED = 42
DEFAULT_TOLERANCE = 1e-6
SPLIT_ASSIGNMENTS = {
    "train": ("r1", "r2", "r3", "r4"),
    "val": ("r5",),
    "test": ("r6",),
}

FIXTURE_DISCLAIMER = (
    "Deterministic formula fixture (target = 2*x1 + 1, x2 = 1) for error-analysis "
    "pipeline verification only; not real-world housing observations or performance evidence."
)


class ErrorAnalysisError(ValueError):
    """Raised when regression inputs or report configurations fail validation."""


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def load_fixture(csv_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load and validate the 6-row deterministic formula fixture."""
    path = Path(csv_path) if csv_path is not None else Path(__file__).resolve().parent / "fixture.csv"
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected_cols = ["record_id", "x1", "x2", "target"]
        if reader.fieldnames != expected_cols:
            raise ErrorAnalysisError(f"Expected CSV columns {expected_cols}, got {reader.fieldnames}")
        for raw in reader:
            rid = (raw.get("record_id") or "").strip()
            if not rid or rid in seen_ids:
                raise ErrorAnalysisError(f"Invalid or duplicate record_id: {rid!r}")
            seen_ids.add(rid)
            try:
                x1 = float(raw["x1"])
                x2 = float(raw["x2"])
                target = float(raw["target"])
            except (TypeError, ValueError) as exc:
                raise ErrorAnalysisError(f"Non-numeric field in record {rid!r}: {exc}") from exc
            if not (math.isfinite(x1) and math.isfinite(x2) and math.isfinite(target)):
                raise ErrorAnalysisError(f"Non-finite numeric value in record {rid!r}")
            rows.append({"record_id": rid, "x1": x1, "x2": x2, "target": target})
    if len(rows) != 6:
        raise ErrorAnalysisError(f"Expected 6 fixture rows, got {len(rows)}")
    return rows


def build_splits(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Partition records strictly into train (r1..r4), val (r5), and test (r6)."""
    by_id = {r["record_id"]: r for r in records}
    splits: dict[str, list[dict[str, Any]]] = {}
    for split_name, ids in SPLIT_ASSIGNMENTS.items():
        splits[split_name] = []
        for rid in ids:
            if rid not in by_id:
                raise ErrorAnalysisError(f"Missing expected record {rid!r} for split {split_name!r}")
            splits[split_name].append(dict(by_id[rid]))
    return splits


def compute_combined_attribute(record: dict[str, Any]) -> float:
    """Compute ratio attribute combination x1 / x2, rejecting zero or missing x2."""
    if not isinstance(record, dict):
        raise ErrorAnalysisError("Record must be a dict")
    for field in ("record_id", "x1", "x2"):
        if field not in record:
            raise ErrorAnalysisError(f"Missing required field {field!r}")
    x1 = record["x1"]
    x2 = record["x2"]
    if not _is_finite_number(x1) or not _is_finite_number(x2):
        raise ErrorAnalysisError(f"Record {record.get('record_id')!r}: x1 and x2 must be finite numbers")
    if float(x2) == 0.0:
        raise ErrorAnalysisError(
            f"Record {record.get('record_id')!r}: cannot compute x1/x2 attribute combination when x2 == 0"
        )
    return float(x1) / float(x2)


def fit_attribute_regressor(train_records: list[dict[str, Any]]) -> dict[str, float]:
    """Fit exact 1D OLS on the engineered attribute combination x1 / x2 using train records only."""
    if len(train_records) < 2:
        raise ErrorAnalysisError("At least 2 training records are required to fit OLS")
    xs = [compute_combined_attribute(r) for r in train_records]
    ys = []
    for r in train_records:
        if not _is_finite_number(r.get("target")):
            raise ErrorAnalysisError(f"Invalid target in record {r.get('record_id')!r}")
        ys.append(float(r["target"]))

    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    denom = sum((x - mean_x) ** 2 for x in xs)
    if denom == 0.0:
        raise ErrorAnalysisError("Training attribute combination has zero variance")
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
    intercept = mean_y - slope * mean_x
    return {"slope": slope, "intercept": intercept, "seed": SEED}


def predict_records(model: dict[str, float], records: list[dict[str, Any]]) -> dict[str, float]:
    """Predict target values for validated records."""
    preds: dict[str, float] = {}
    for rec in records:
        feat = compute_combined_attribute(rec)
        preds[rec["record_id"]] = model["slope"] * feat + model["intercept"]
    return preds


def _categorize_error(residual: float, custom_reason: str | None) -> str:
    if custom_reason:
        return custom_reason
    if residual < 0:
        return "underprediction"
    return "overprediction"


def build_error_analysis_report(
    records_by_split: dict[str, list[dict[str, Any]]],
    model: dict[str, float],
    injected_errors: dict[str, tuple[float, str]] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Build a structured error-analysis report; only mismatches exceeding tolerance appear in error_rows."""
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ErrorAnalysisError(f"Invalid tolerance: {tolerance!r}")

    all_eval_ids = {
        rec["record_id"]
        for split_name in ("val", "test")
        for rec in records_by_split.get(split_name, [])
    }
    overrides = injected_errors or {}
    unknown_override_ids = sorted(set(overrides.keys()) - all_eval_ids)
    if unknown_override_ids:
        raise ErrorAnalysisError(f"Injected error references unknown/non-eval record(s): {unknown_override_ids}")

    error_rows: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()
    abs_errors: list[float] = []
    sq_errors: list[float] = []
    total_evaluated = 0
    correct_count = 0

    for split_name in ("val", "test"):
        rows = records_by_split.get(split_name, [])
        preds = predict_records(model, rows)
        for rec in rows:
            rid = rec["record_id"]
            expected = float(rec["target"])
            predicted = preds[rid]
            custom_reason: str | None = None
            if rid in overrides:
                override_val, override_reason = overrides[rid]
                if not _is_finite_number(override_val) or not isinstance(override_reason, str) or not override_reason.strip():
                    raise ErrorAnalysisError(f"Invalid injected error specification for {rid!r}")
                predicted = float(override_val)
                custom_reason = override_reason.strip()

            residual = predicted - expected
            abs_err = abs(residual)
            total_evaluated += 1
            abs_errors.append(abs_err)
            sq_errors.append(residual * residual)

            if abs_err > tolerance:
                reason = _categorize_error(residual, custom_reason)
                reason_counts[reason] += 1
                error_rows.append(
                    {
                        "record_id": rid,
                        "split": split_name,
                        "expected": expected,
                        "predicted": predicted,
                        "residual": residual,
                        "abs_error": abs_err,
                        "reason_category": reason,
                    }
                )
            else:
                correct_count += 1

    error_count = len(error_rows)
    if error_count + correct_count != total_evaluated or sum(reason_counts.values()) != error_count:
        raise AssertionError("Aggregate error counts diverged from detailed error rows")

    return {
        "is_synthetic_pipeline_verification": True,
        "disclaimer": FIXTURE_DISCLAIMER,
        "python_version": sys.version.split()[0],
        "model": model,
        "tolerance": tolerance,
        "error_rows": error_rows,
        "summary": {
            "total_evaluated": total_evaluated,
            "correct_count": correct_count,
            "error_count": error_count,
            "counts_by_reason": dict(reason_counts),
            "mae": (sum(abs_errors) / total_evaluated) if total_evaluated else 0.0,
            "rmse": math.sqrt(sum(sq_errors) / total_evaluated) if total_evaluated else 0.0,
            "max_abs_error": max(abs_errors) if abs_errors else 0.0,
        },
    }


def run_pipeline(
    injected_errors: dict[str, tuple[float, str]] | None = None,
) -> dict[str, Any]:
    """Run train-only fit and produce error-analysis report on val/test."""
    records = load_fixture()
    splits = build_splits(records)
    model = fit_attribute_regressor(splits["train"])
    default_injected = (
        {"r6": (5.0, "deliberate_wrong_prediction")}
        if injected_errors is None
        else injected_errors
    )
    return build_error_analysis_report(splits, model, injected_errors=default_injected)
