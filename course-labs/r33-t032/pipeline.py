"""Deterministic leakage-free split manifest for Chapter 6 (Making Predictions)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SEED = 42
MAX_ROWS = 32
FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"
REQUIRED_COLUMNS = ("record_id", "group_id", "x1", "x2", "label")

FIXED_SPLIT_GROUPS: Dict[str, Tuple[str, ...]] = {
    "train": ("g1", "g2"),
    "val": ("g3",),
    "test": ("g4",),
}


def load_fixture(csv_path: Path | str = FIXTURE_PATH) -> List[Dict[str, Any]]:
    """Load the 8-row synthetic classification fixture and validate column contract."""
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
            grp_id = (raw.get("group_id") or "").strip()
            if not rec_id or not grp_id:
                raise ValueError("record_id and group_id must be non-empty strings.")
            if rec_id in seen_ids:
                raise ValueError(f"Duplicate record_id '{rec_id}' in fixture.")
            seen_ids.add(rec_id)

            x1 = float(raw["x1"])
            x2 = float(raw["x2"])
            label = int(raw["label"])
            if label not in (0, 1):
                raise ValueError(f"Expected binary label in {{0, 1}}, got {label} for {rec_id}.")

            row: Dict[str, Any] = {
                "record_id": rec_id,
                "group_id": grp_id,
                "x1": x1,
                "x2": x2,
                "label": label,
            }
            if "timestamp" in reader.fieldnames and raw.get("timestamp") not in (None, ""):
                row["timestamp"] = int(raw["timestamp"])
            rows.append(row)

    if len(rows) > MAX_ROWS:
        raise ValueError(f"Row count {len(rows)} exceeds bounded CPU cap {MAX_ROWS}.")
    return rows


def build_split_manifest(
    rows: Sequence[Mapping[str, Any]],
    split_groups: Mapping[str, Sequence[str]] = FIXED_SPLIT_GROUPS,
    seed: int = SEED,
) -> Dict[str, Any]:
    """
    Create a deterministic, group-disjoint stratified split manifest writing exact
    record_ids and group_ids to train, val, and test.
    """
    group_to_split: Dict[str, str] = {}
    for split_name, groups in split_groups.items():
        for grp in groups:
            if grp in group_to_split:
                raise ValueError(
                    f"Group leakage: group_id '{grp}' assigned to multiple splits "
                    f"('{group_to_split[grp]}' and '{split_name}')."
                )
            group_to_split[grp] = split_name

    splits: Dict[str, List[Dict[str, Any]]] = {name: [] for name in ("train", "val", "test")}
    seen_ids: set[str] = set()

    for row in rows:
        rec_id = row["record_id"]
        grp_id = row["group_id"]
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate record_id '{rec_id}' across dataset.")
        seen_ids.add(rec_id)
        if grp_id not in group_to_split:
            raise ValueError(f"Group '{grp_id}' for record '{rec_id}' is not mapped to any split.")
        splits[group_to_split[grp_id]].append(dict(row))

    manifest = {
        "seed": seed,
        "strategy": "deterministic_group_stratified",
        "splits": {
            name: {
                "record_ids": [r["record_id"] for r in split_rows],
                "group_ids": sorted({r["group_id"] for r in split_rows}),
                "label_counts": {
                    "0": sum(1 for r in split_rows if r["label"] == 0),
                    "1": sum(1 for r in split_rows if r["label"] == 1),
                },
            }
            for name, split_rows in splits.items()
        },
        "split_rows": splits,
    }
    validate_split_manifest(manifest, rows)
    return manifest


def validate_split_manifest(
    manifest: Mapping[str, Any],
    rows: Sequence[Mapping[str, Any]],
    enforce_chronological: bool = False,
) -> None:
    """Reject overlapping record_ids, overlapping group_ids, missing records, or time leakage."""
    splits_meta = manifest.get("splits", {})
    split_names = ("train", "val", "test")
    for name in split_names:
        if name not in splits_meta or not splits_meta[name]["record_ids"]:
            raise ValueError(f"Split '{name}' must be non-empty.")

    seen_records: Dict[str, str] = {}
    seen_groups: Dict[str, str] = {}
    row_by_id = {r["record_id"]: r for r in rows}

    for name in split_names:
        rec_ids = splits_meta[name]["record_ids"]
        if len(rec_ids) != len(set(rec_ids)):
            raise ValueError(f"Duplicate record_id within split '{name}'.")
        for rec_id in rec_ids:
            if rec_id not in row_by_id:
                raise ValueError(f"Unknown record_id '{rec_id}' in split '{name}'.")
            if rec_id in seen_records:
                raise ValueError(
                    f"Record leakage: '{rec_id}' appears in both '{seen_records[rec_id]}' and '{name}'."
                )
            seen_records[rec_id] = name

        declared_groups = set(splits_meta[name]["group_ids"])
        actual_groups = {row_by_id[rid]["group_id"] for rid in rec_ids}
        if declared_groups != actual_groups:
            raise ValueError(f"Group mismatch in split '{name}': {declared_groups} != {actual_groups}.")
        for grp in actual_groups:
            if grp in seen_groups:
                raise ValueError(
                    f"Group leakage: '{grp}' appears in both '{seen_groups[grp]}' and '{name}'."
                )
            seen_groups[grp] = name

    if set(seen_records.keys()) != set(row_by_id.keys()):
        missing = sorted(set(row_by_id.keys()) - set(seen_records.keys()))
        raise ValueError(f"Manifest omitted record_ids: {missing}")

    if enforce_chronological:
        train_times = [row_by_id[rid]["timestamp"] for rid in splits_meta["train"]["record_ids"]]
        val_times = [row_by_id[rid]["timestamp"] for rid in splits_meta["val"]["record_ids"]]
        test_times = [row_by_id[rid]["timestamp"] for rid in splits_meta["test"]["record_ids"]]
        if max(train_times) > min(val_times):
            raise ValueError(
                f"Chronological leakage: max(train)={max(train_times)} > min(val)={min(val_times)}."
            )
        if max(val_times) > min(test_times):
            raise ValueError(
                f"Chronological leakage: max(val)={max(val_times)} > min(test)={min(test_times)}."
            )


def make_chronological_manifest(
    rows: Sequence[Mapping[str, Any]],
    train_end: int,
    val_end: int,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Partition timestamped records chronologically (train <= train_end < val <= val_end < test)."""
    splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for row in sorted(rows, key=lambda r: (r["timestamp"], r["record_id"])):
        ts = row["timestamp"]
        if ts <= train_end:
            splits["train"].append(dict(row))
        elif ts <= val_end:
            splits["val"].append(dict(row))
        else:
            splits["test"].append(dict(row))

    manifest = {
        "seed": seed,
        "strategy": "chronological_time_split",
        "splits": {
            name: {
                "record_ids": [r["record_id"] for r in split_rows],
                "group_ids": sorted({r["group_id"] for r in split_rows}),
                "timestamps": [r["timestamp"] for r in split_rows],
            }
            for name, split_rows in splits.items()
        },
        "split_rows": splits,
    }
    validate_split_manifest(manifest, rows, enforce_chronological=True)
    return manifest


def fit_decision_stump(train_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Fit a minimal Gini decision stump on x1 using only the training split."""
    xs = sorted({r["x1"] for r in train_rows})
    best_threshold: Optional[float] = None
    best_gini = float("inf")
    best_left_probs = [0.5, 0.5]
    best_right_probs = [0.5, 0.5]

    for a, b in zip(xs, xs[1:]):
        thresh = 0.5 * (a + b)
        left = [r for r in train_rows if r["x1"] <= thresh]
        right = [r for r in train_rows if r["x1"] > thresh]
        if not left or not right:
            continue

        def _gini(subset: Sequence[Mapping[str, Any]]) -> Tuple[float, List[float]]:
            n = len(subset)
            p0 = sum(1 for r in subset if r["label"] == 0) / n
            p1 = 1.0 - p0
            return 1.0 - (p0 * p0 + p1 * p1), [p0, p1]

        g_left, p_left = _gini(left)
        g_right, p_right = _gini(right)
        weighted = (len(left) * g_left + len(right) * g_right) / len(train_rows)
        if weighted < best_gini:
            best_gini = weighted
            best_threshold = thresh
            best_left_probs = p_left
            best_right_probs = p_right

    if best_threshold is None:
        raise ValueError("Unable to find valid split threshold on training rows.")

    return {
        "feature": "x1",
        "threshold": best_threshold,
        "left_probs": best_left_probs,
        "right_probs": best_right_probs,
    }


def predict_stump(model: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Produce class predictions and Gini probabilities (Chapter 6 Making Predictions)."""
    outputs: List[Dict[str, Any]] = []
    for row in rows:
        probs = (
            list(model["left_probs"])
            if row["x1"] <= model["threshold"]
            else list(model["right_probs"])
        )
        pred_label = 0 if probs[0] >= probs[1] else 1
        outputs.append(
            {
                "record_id": row["record_id"],
                "predicted_label": pred_label,
                "probabilities": probs,
                "true_label": row["label"],
            }
        )
    return outputs


def run_pipeline(csv_path: Path | str = FIXTURE_PATH, seed: int = SEED) -> Dict[str, Any]:
    """Run deterministic split manifest construction and Chapter 6 Making Predictions check."""
    rows = load_fixture(csv_path)
    manifest = build_split_manifest(rows, seed=seed)
    stump = fit_decision_stump(manifest["split_rows"]["train"])
    val_preds = predict_stump(stump, manifest["split_rows"]["val"])
    test_preds = predict_stump(stump, manifest["split_rows"]["test"])

    return {
        "task_id": "R33-T032",
        "seed": seed,
        "is_synthetic_smoke_fixture": True,
        "disclaimer": (
            "Pipeline verification only on 8 synthetic rows; not observations from the named "
            "real dataset and not evidence of real-world or clinical performance."
        ),
        "manifest": {
            "strategy": manifest["strategy"],
            "splits": manifest["splits"],
        },
        "model": stump,
        "val_predictions": val_preds,
        "test_predictions": test_preds,
    }


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
