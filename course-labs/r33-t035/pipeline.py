"""Training-only scaling preprocessing and centroid contract (Chapter 9: Multiple Initializations)."""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

SEED = 42
MAX_ROWS = 32
FIXED_CENTROIDS: Tuple[Tuple[float, float], ...] = ((0.0, 0.0), (5.0, 5.0))
FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"
REQUIRED_COLUMNS = ("record_id", "x1", "x2")

SPLIT_IDS: Dict[str, Tuple[str, ...]] = {
    "train": ("p1", "p2", "p4", "p5"),
    "val": ("p3",),
    "test": ("p6",),
}


def load_fixture(csv_path: Path | str = FIXTURE_PATH) -> List[Dict[str, Any]]:
    """Load the 6-point synthetic clustering fixture with schema (record_id, x1, x2)."""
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
            if not rec_id:
                raise ValueError("record_id must be non-empty.")
            if rec_id in seen_ids:
                raise ValueError(f"Duplicate record_id '{rec_id}' in fixture.")
            seen_ids.add(rec_id)
            x1 = float(raw["x1"])
            x2 = float(raw["x2"])
            if not (math.isfinite(x1) and math.isfinite(x2)):
                raise ValueError(f"Non-finite coordinates for '{rec_id}'.")
            rows.append({"record_id": rec_id, "x1": x1, "x2": x2})

    if len(rows) > MAX_ROWS:
        raise ValueError(f"Row count {len(rows)} exceeds bounded CPU cap {MAX_ROWS}.")
    return rows


def split_records(
    rows: Sequence[Mapping[str, Any]],
    split_ids: Mapping[str, Sequence[str]] = SPLIT_IDS,
) -> Dict[str, List[Dict[str, Any]]]:
    """Partition records into strictly disjoint train/val/test splits."""
    row_by_id = {r["record_id"]: dict(r) for r in rows}
    seen: Dict[str, str] = {}
    splits: Dict[str, List[Dict[str, Any]]] = {}

    for split_name, ids in split_ids.items():
        splits[split_name] = []
        for rec_id in ids:
            if rec_id in seen:
                raise ValueError(f"Contamination detected: '{rec_id}' in '{seen[rec_id]}' and '{split_name}'.")
            if rec_id not in row_by_id:
                raise ValueError(f"Unknown record_id '{rec_id}' in split '{split_name}'.")
            seen[rec_id] = split_name
            splits[split_name].append(row_by_id[rec_id])
    return splits


def validate_no_contamination(
    train_rows: Sequence[Mapping[str, Any]],
    heldout_rows: Sequence[Mapping[str, Any]],
) -> None:
    """Reject any overlap of record_ids between training and held-out sets."""
    train_ids = {r["record_id"] for r in train_rows}
    heldout_ids = {r["record_id"] for r in heldout_rows}
    overlap = sorted(train_ids & heldout_ids)
    if overlap:
        raise ValueError(f"Contamination detected: overlapping record_ids {overlap} across splits.")


class TrainOnlyStandardScaler:
    """
    Standardizes (x1, x2) using parameters fit strictly on training data.

    The public `transform()` method is strictly read-only: it takes only `rows` and
    cannot refit or mutate `mean_` or `std_` on held-out inputs.
    """

    def __init__(self, allowed_train_ids: Optional[Sequence[str]] = None) -> None:
        self._allowed_train_ids = frozenset(allowed_train_ids) if allowed_train_ids is not None else None
        self._mean: Optional[Tuple[float, float]] = None
        self._std: Optional[Tuple[float, float]] = None
        self._fitted_ids: frozenset[str] = frozenset()

    @property
    def mean_(self) -> Tuple[float, float]:
        if self._mean is None:
            raise RuntimeError("Scaler has not been fitted yet.")
        return self._mean

    @property
    def std_(self) -> Tuple[float, float]:
        if self._std is None:
            raise RuntimeError("Scaler has not been fitted yet.")
        return self._std

    @property
    def fitted_record_ids_(self) -> Tuple[str, ...]:
        return tuple(sorted(self._fitted_ids))

    def fit(self, train_rows: Sequence[Mapping[str, Any]], split_name: str = "train") -> "TrainOnlyStandardScaler":
        if split_name != "train":
            raise ValueError(f"Refusing to fit scaler on non-training split '{split_name}'.")
        if not train_rows:
            raise ValueError("train_rows must be non-empty.")

        rec_ids = [r["record_id"] for r in train_rows]
        if len(rec_ids) != len(set(rec_ids)):
            raise ValueError("Duplicate record_id detected in training rows.")
        if self._allowed_train_ids is not None:
            disallowed = sorted(set(rec_ids) - self._allowed_train_ids)
            if disallowed:
                raise ValueError(
                    f"Contamination detected: non-training record_ids {disallowed} passed to fit()."
                )

        n = float(len(train_rows))
        mean_x1 = sum(float(r["x1"]) for r in train_rows) / n
        mean_x2 = sum(float(r["x2"]) for r in train_rows) / n
        var_x1 = sum((float(r["x1"]) - mean_x1) ** 2 for r in train_rows) / n
        var_x2 = sum((float(r["x2"]) - mean_x2) ** 2 for r in train_rows) / n
        std_x1 = math.sqrt(var_x1) if var_x1 > 0.0 else 1.0
        std_x2 = math.sqrt(var_x2) if var_x2 > 0.0 else 1.0

        self._mean = (mean_x1, mean_x2)
        self._std = (std_x1, std_x2)
        self._fitted_ids = frozenset(rec_ids)
        return self

    def transform(self, rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        """Pure transform using retained training parameters; never modifies fitted state."""
        if self._mean is None or self._std is None:
            raise RuntimeError("Scaler must be fitted on training rows before transform().")
        if not rows:
            raise ValueError("rows must be non-empty.")

        mx1, mx2 = self._mean
        sx1, sx2 = self._std
        values: List[List[float]] = []
        for row in rows:
            z1 = float((float(row["x1"]) - mx1) / sx1)
            z2 = float((float(row["x2"]) - mx2) / sx2)
            values.append([z1, z2])

        return {
            "record_ids": [r["record_id"] for r in rows],
            "values": values,
            "dtype": "float64",
            "shape": (len(values), 2),
        }


def assign_nearest_centroids(
    rows: Sequence[Mapping[str, Any]],
    centroids: Sequence[Tuple[float, float]] = FIXED_CENTROIDS,
) -> List[int]:
    """Assign each point to its nearest centroid by squared Euclidean distance."""
    assignments: List[int] = []
    for row in rows:
        px, py = float(row["x1"]), float(row["x2"])
        best_idx = min(
            range(len(centroids)),
            key=lambda idx: (px - centroids[idx][0]) ** 2 + (py - centroids[idx][1]) ** 2,
        )
        assignments.append(best_idx)
    return assignments


def run_kmeans_multiple_init(
    vectors: Sequence[Sequence[float]],
    k: int = 2,
    n_init: int = 4,
    max_iter: int = 10,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Bounded CPU multi-initialization K-Means selecting lowest inertia across seeds."""
    if k <= 0 or k > len(vectors):
        raise ValueError("k must be between 1 and len(vectors).")

    rng = random.Random(seed)
    best_inertia = float("inf")
    best_centroids: List[List[float]] = []
    best_labels: List[int] = []

    for _ in range(n_init):
        init_indices = rng.sample(range(len(vectors)), k)
        centroids = [list(vectors[i]) for i in init_indices]
        labels = [0] * len(vectors)

        for _step in range(max_iter):
            new_labels = [
                min(
                    range(k),
                    key=lambda c: (v[0] - centroids[c][0]) ** 2 + (v[1] - centroids[c][1]) ** 2,
                )
                for v in vectors
            ]
            new_centroids: List[List[float]] = []
            for c in range(k):
                members = [v for v, lbl in zip(vectors, new_labels) if lbl == c]
                if members:
                    new_centroids.append(
                        [
                            sum(m[0] for m in members) / len(members),
                            sum(m[1] for m in members) / len(members),
                        ]
                    )
                else:
                    new_centroids.append(list(centroids[c]))
            labels = new_labels
            if new_centroids == centroids:
                break
            centroids = new_centroids

        inertia = sum(
            (v[0] - centroids[lbl][0]) ** 2 + (v[1] - centroids[lbl][1]) ** 2
            for v, lbl in zip(vectors, labels)
        )
        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids
            best_labels = labels

    return {
        "n_init": n_init,
        "best_inertia": best_inertia,
        "centroids": best_centroids,
        "labels": best_labels,
    }


def run_pipeline(csv_path: Path | str = FIXTURE_PATH, seed: int = SEED) -> Dict[str, Any]:
    """Run training-only scaling, held-out transforms, and fixed-centroid verification."""
    rows = load_fixture(csv_path)
    splits = split_records(rows)
    validate_no_contamination(splits["train"], splits["val"] + splits["test"])

    scaler = TrainOnlyStandardScaler(allowed_train_ids=SPLIT_IDS["train"])
    scaler.fit(splits["train"], split_name="train")

    train_scaled = scaler.transform(splits["train"])
    val_scaled = scaler.transform(splits["val"])
    test_scaled = scaler.transform(splits["test"])
    all_scaled = scaler.transform(rows)

    kmeans_summary = run_kmeans_multiple_init(train_scaled["values"], k=2, n_init=4, seed=seed)
    centroid_assignments = assign_nearest_centroids(rows, centroids=FIXED_CENTROIDS)

    return {
        "task_id": "R33-T035",
        "seed": seed,
        "is_synthetic_smoke_fixture": True,
        "disclaimer": (
            "Synthetic 6-point fixture for preprocessing and centroid contract verification only; "
            "not a real dataset or evidence of real-world performance."
        ),
        "split_record_ids": {k: [r["record_id"] for r in v] for k, v in splits.items()},
        "fitted_scaler_params": {
            "fitted_on": list(scaler.fitted_record_ids_),
            "mean": list(scaler.mean_),
            "std": list(scaler.std_),
        },
        "scaled_outputs": {
            "train": {"dtype": train_scaled["dtype"], "shape": list(train_scaled["shape"]), "values": train_scaled["values"]},
            "val": {"dtype": val_scaled["dtype"], "shape": list(val_scaled["shape"]), "values": val_scaled["values"]},
            "test": {"dtype": test_scaled["dtype"], "shape": list(test_scaled["shape"]), "values": test_scaled["values"]},
            "all": {"dtype": all_scaled["dtype"], "shape": list(all_scaled["shape"]), "values": all_scaled["values"]},
        },
        "fixed_centroids_assignments": centroid_assignments,
        "kmeans_multi_init_train": kmeans_summary,
    }


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
