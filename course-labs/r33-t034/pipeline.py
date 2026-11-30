"""Evaluation metric verification and cross-check for Chapter 16 text fixture."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union

SEED = 42
MAX_RECORDS = 32
FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"
REQUIRED_COLUMNS = ("record_id", "text", "label")

SPLIT_IDS: Dict[str, Tuple[str, ...]] = {
    "train": ("t1", "t3"),
    "val": ("t2", "t4"),
    "test": ("t5", "t6"),
}


def load_fixture(csv_path: Path | str = FIXTURE_PATH) -> List[Dict[str, Any]]:
    """Load the 6-record fictional text fixture and validate schema (record_id, text, label)."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Fixture CSV is empty.")
        missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        rows: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for raw in reader:
            rec_id = (raw.get("record_id") or "").strip()
            text = (raw.get("text") or "").strip()
            if not rec_id or not text:
                raise ValueError("record_id and text must be non-empty.")
            if rec_id in seen_ids:
                raise ValueError(f"Duplicate record_id '{rec_id}'.")
            seen_ids.add(rec_id)
            label = int(raw["label"])
            if label not in (0, 1):
                raise ValueError(f"Binary label must be 0 or 1, got {label} for {rec_id}.")
            rows.append({"record_id": rec_id, "text": text, "label": label})

    if len(rows) > MAX_RECORDS:
        raise ValueError(f"Row count {len(rows)} exceeds bounded CPU cap {MAX_RECORDS}.")
    return rows


def split_records(
    rows: Sequence[Mapping[str, Any]],
    split_ids: Mapping[str, Sequence[str]] = SPLIT_IDS,
) -> Dict[str, List[Dict[str, Any]]]:
    """Separate text records into strictly disjoint train/val/test splits."""
    row_by_id = {r["record_id"]: dict(r) for r in rows}
    seen: Dict[str, str] = {}
    splits: Dict[str, List[Dict[str, Any]]] = {}

    for split_name, ids in split_ids.items():
        splits[split_name] = []
        for rec_id in ids:
            if rec_id in seen:
                raise ValueError(f"Split leakage: '{rec_id}' in '{seen[rec_id]}' and '{split_name}'.")
            if rec_id not in row_by_id:
                raise ValueError(f"Unknown record_id '{rec_id}' in split '{split_name}'.")
            seen[rec_id] = split_name
            splits[split_name].append(row_by_id[rec_id])
    return splits


def _safe_divide(
    numerator: float,
    denominator: float,
    metric_name: str,
    zero_division: Union[float, str] = 0.0,
) -> Tuple[float, bool]:
    if denominator == 0.0:
        if zero_division == "raise":
            raise ZeroDivisionError(f"Zero denominator encountered while computing {metric_name}.")
        return float(zero_division), True
    return numerator / denominator, False


def compute_binary_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    positive_label: int = 1,
    zero_division: Union[float, str] = 0.0,
) -> Dict[str, Any]:
    """
    Compute binary precision, recall, F1, and accuracy with explicit averaging ('binary')
    and explicit zero-denominator handling.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} != len(y_pred)={len(y_pred)}.")
    if not y_true:
        raise ValueError("y_true and y_pred must be non-empty.")

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == positive_label and p == positive_label)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t != positive_label and p == positive_label)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == positive_label and p != positive_label)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t != positive_label and p != positive_label)

    precision, prec_zero = _safe_divide(tp, tp + fp, "precision", zero_division)
    recall, rec_zero = _safe_divide(tp, tp + fn, "recall", zero_division)
    f1, f1_zero = _safe_divide(2.0 * precision * recall, precision + recall, "f1", zero_division)
    accuracy = (tp + tn) / len(y_true)

    return {
        "averaging": "binary",
        "positive_label": positive_label,
        "zero_division_policy": zero_division,
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "zero_denominator_flags": {
            "precision": prec_zero,
            "recall": rec_zero,
            "f1": f1_zero,
        },
    }


def compute_macro_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    labels: Tuple[int, ...] = (0, 1),
    zero_division: Union[float, str] = 0.0,
) -> Dict[str, Any]:
    """Compute unweighted macro-averaged precision, recall, and F1 across labels."""
    per_class = {
        lbl: compute_binary_metrics(y_true, y_pred, positive_label=lbl, zero_division=zero_division)
        for lbl in labels
    }
    n_cls = len(labels)
    return {
        "averaging": "macro",
        "labels": list(labels),
        "zero_division_policy": zero_division,
        "precision": sum(per_class[lbl]["precision"] for lbl in labels) / n_cls,
        "recall": sum(per_class[lbl]["recall"] for lbl in labels) / n_cls,
        "f1": sum(per_class[lbl]["f1"] for lbl in labels) / n_cls,
        "per_class": per_class,
    }


def cross_check_binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    """Independent reference implementation using set indices to cross-check precision/recall/F1."""
    true_pos_idx = {i for i, y in enumerate(y_true) if y == 1}
    pred_pos_idx = {i for i, y in enumerate(y_pred) if y == 1}
    matched = len(true_pos_idx & pred_pos_idx)
    precision = matched / len(pred_pos_idx) if pred_pos_idx else 0.0
    recall = matched / len(true_pos_idx) if true_pos_idx else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true)
    return {"precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def compute_regression_mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Reference Mean Absolute Error check: sum(|y_true - y_pred|) / n."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and of equal length.")
    return sum(abs(float(t) - float(p)) for t, p in zip(y_true, y_pred)) / len(y_true)


def fit_token_classifier(train_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Fit a minimal token-presence classifier using training records only."""
    token_scores: Dict[str, int] = {}
    for row in train_rows:
        delta = 1 if row["label"] == 1 else -1
        for token in row["text"].lower().split():
            token_scores[token] = token_scores.get(token, 0) + delta
    majority = 1 if sum(r["label"] for r in train_rows) >= len(train_rows) / 2.0 else 0
    return {"token_scores": token_scores, "default_label": majority}


def predict_token_classifier(
    model: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]
) -> List[int]:
    """Predict binary labels on held-out text records."""
    preds: List[int] = []
    scores = model["token_scores"]
    for row in rows:
        total = sum(scores.get(tok, 0) for tok in row["text"].lower().split())
        if total > 0:
            preds.append(1)
        elif total < 0:
            preds.append(0)
        else:
            preds.append(int(model["default_label"]))
    return preds


def run_pipeline(csv_path: Path | str = FIXTURE_PATH, seed: int = SEED) -> Dict[str, Any]:
    """Run metric cross-checks and held-out text evaluation."""
    rows = load_fixture(csv_path)
    splits = split_records(rows)
    model = fit_token_classifier(splits["train"])

    val_true = [r["label"] for r in splits["val"]]
    val_pred = predict_token_classifier(model, splits["val"])
    test_true = [r["label"] for r in splits["test"]]
    test_pred = predict_token_classifier(model, splits["test"])

    cls_ref_true = [1, 1, 0, 0]
    cls_ref_pred = [1, 0, 1, 0]
    cls_ref = compute_binary_metrics(cls_ref_true, cls_ref_pred)
    cls_ref_xcheck = cross_check_binary_metrics(cls_ref_true, cls_ref_pred)

    reg_mae_ref = compute_regression_mae([1, 2, 3], [1, 3, 2])

    return {
        "task_id": "R33-T034",
        "seed": seed,
        "is_synthetic_smoke_fixture": True,
        "disclaimer": (
            "Fictional 6-record text fixture for evaluation metric verification only; "
            "not a real Shakespeare corpus or real-world performance evidence."
        ),
        "split_record_ids": {k: [r["record_id"] for r in v] for k, v in splits.items()},
        "canonical_classification_check": {
            "y_true": cls_ref_true,
            "y_pred": cls_ref_pred,
            "binary": cls_ref,
            "cross_check": cls_ref_xcheck,
        },
        "canonical_regression_mae_check": {
            "y_true": [1, 2, 3],
            "y_pred": [1, 3, 2],
            "mae": reg_mae_ref,
        },
        "val_metrics_binary": compute_binary_metrics(val_true, val_pred),
        "val_metrics_macro": compute_macro_metrics(val_true, val_pred),
        "test_metrics_binary": compute_binary_metrics(test_true, test_pred),
        "test_metrics_macro": compute_macro_metrics(test_true, test_pred),
    }


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
