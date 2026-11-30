"""R33-T043: Minimal majority-class baseline vs LeakyReLU comparison on 4x4 images.

All baseline and model parameters are fit exclusively on the training split.
Predictions and accuracy are evaluated on fixed held-out validation/test splits.
"""

from collections import Counter
import math
from numbers import Real
import random
from typing import Any

IMAGE_HEIGHT = 4
IMAGE_WIDTH = 4
VALID_LABELS = (0, 1)


def _validate_image_record(record: Any) -> tuple[str, str, list[float], int]:
    """Validate schema (record_id, group_id, pixels, label) and flatten pixels to 0..1."""
    if not isinstance(record, dict):
        raise ValueError("Each record must be a dictionary")

    for field in ("record_id", "group_id", "pixels", "label"):
        if field not in record:
            raise ValueError(f"Missing required field '{field}'")

    record_id = record["record_id"]
    group_id = record["group_id"]
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("record_id must be a non-empty string")
    if not isinstance(group_id, str) or not group_id.strip():
        raise ValueError("group_id must be a non-empty string")

    label = record["label"]
    if isinstance(label, bool) or not isinstance(label, int) or label not in VALID_LABELS:
        raise ValueError(f"label must be 0 or 1, got {label!r}")

    pixels = record["pixels"]
    if not isinstance(pixels, (list, tuple)) or len(pixels) != IMAGE_HEIGHT:
        raise ValueError(f"pixels must have {IMAGE_HEIGHT} rows")

    flat_pixels: list[float] = []
    for row in pixels:
        if not isinstance(row, (list, tuple)) or len(row) != IMAGE_WIDTH:
            raise ValueError(f"Each pixel row must have length {IMAGE_WIDTH}")
        for value in row:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"Pixel value must be numeric, got {value!r}")
            fval = float(value)
            if not math.isfinite(fval) or not (0.0 <= fval <= 255.0):
                raise ValueError(f"Pixel value must be in [0, 255], got {value!r}")
            flat_pixels.append(fval / 255.0)

    return record_id.strip(), group_id.strip(), flat_pixels, label


def split_by_groups(
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    split_groups: dict[str, list[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Validate records and partition strictly by disjoint group_id assignments."""
    if not records:
        raise ValueError("records cannot be empty")

    required_splits = ("train", "validation", "test")
    if set(split_groups.keys()) != set(required_splits):
        raise ValueError("split_groups must contain train, validation, and test")

    seen_ids: set[str] = set()
    group_to_split: dict[str, str] = {}
    for split_name in required_splits:
        groups = split_groups[split_name]
        if not groups:
            raise ValueError(f"{split_name} split must declare at least one group_id")
        for gid in groups:
            if gid in group_to_split:
                raise ValueError(f"Group leakage detected: group_id '{gid}' assigned to multiple splits")
            group_to_split[gid] = split_name

    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in required_splits}
    for record in records:
        rid, gid, _, _ = _validate_image_record(record)
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id detected: '{rid}'")
        seen_ids.add(rid)
        if gid not in group_to_split:
            raise ValueError(f"Undeclared group_id '{gid}' for record '{rid}'")
        splits[group_to_split[gid]].append(dict(record))

    for split_name in required_splits:
        if not splits[split_name]:
            raise ValueError(f"{split_name} split is empty")

    return splits


class MajorityClassBaseline:
    """Simplest honest image-classification baseline: training majority class."""

    is_naive_baseline = True

    def __init__(self) -> None:
        self.majority_class_: int | None = None
        self.class_counts_: dict[int, int] | None = None
        self.train_record_ids_: tuple[str, ...] = ()

    def fit(self, train_records: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> "MajorityClassBaseline":
        if not train_records:
            raise ValueError("Training records cannot be empty")

        seen_ids: set[str] = set()
        counts: Counter[int] = Counter()
        ids: list[str] = []
        for record in train_records:
            rid, _, _, label = _validate_image_record(record)
            if rid in seen_ids:
                raise ValueError(f"Duplicate training record_id '{rid}'")
            seen_ids.add(rid)
            counts[label] += 1
            ids.append(rid)

        # Deterministic tie-break toward smaller label when counts match.
        best_label = min(counts.keys(), key=lambda lbl: (-counts[lbl], lbl))
        self.majority_class_ = best_label
        self.class_counts_ = dict(sorted(counts.items()))
        self.train_record_ids_ = tuple(ids)
        return self

    def predict(self, records: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> list[int]:
        """Predict training majority class without fitting or mutating state."""
        if self.majority_class_ is None:
            raise RuntimeError("Baseline must be fit on training data before calling predict")
        if not records:
            raise ValueError("Evaluation records cannot be empty")

        predictions: list[int] = []
        for record in records:
            _validate_image_record(record)
            predictions.append(self.majority_class_)
        return predictions


class LeakyReLUClassifier:
    """Small deterministic CPU-only 2-layer Leaky ReLU binary classifier (Ch. 11)."""

    is_naive_baseline = False

    def __init__(
        self,
        hidden_units: int = 4,
        alpha: float = 0.2,
        learning_rate: float = 0.25,
        epochs: int = 120,
        seed: int = 42,
    ) -> None:
        self.hidden_units = hidden_units
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.seed = seed
        self.w1_: list[list[float]] | None = None
        self.b1_: list[float] | None = None
        self.w2_: list[float] | None = None
        self.b2_: float = 0.0

    @staticmethod
    def _sigmoid(z: float) -> float:
        clamped = max(-30.0, min(30.0, z))
        return 1.0 / (1.0 + math.exp(-clamped))

    def _leaky_relu(self, z: float) -> float:
        return z if z >= 0.0 else self.alpha * z

    def _leaky_relu_grad(self, z: float) -> float:
        return 1.0 if z >= 0.0 else self.alpha

    def fit(self, train_records: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> "LeakyReLUClassifier":
        if not train_records:
            raise ValueError("Training records cannot be empty")

        samples: list[tuple[list[float], int]] = []
        seen_ids: set[str] = set()
        for record in train_records:
            rid, _, flat_pixels, label = _validate_image_record(record)
            if rid in seen_ids:
                raise ValueError(f"Duplicate training record_id '{rid}'")
            seen_ids.add(rid)
            samples.append((flat_pixels, label))

        n_features = IMAGE_HEIGHT * IMAGE_WIDTH
        rng = random.Random(self.seed)
        scale = math.sqrt(2.0 / n_features)
        w1 = [[rng.gauss(0.0, scale) for _ in range(n_features)] for _ in range(self.hidden_units)]
        b1 = [0.0 for _ in range(self.hidden_units)]
        w2 = [rng.gauss(0.0, math.sqrt(1.0 / self.hidden_units)) for _ in range(self.hidden_units)]
        b2 = 0.0

        n = float(len(samples))
        for _ in range(self.epochs):
            grad_w1 = [[0.0] * n_features for _ in range(self.hidden_units)]
            grad_b1 = [0.0] * self.hidden_units
            grad_w2 = [0.0] * self.hidden_units
            grad_b2 = 0.0

            for x, y in samples:
                z1 = [sum(w1[h][j] * x[j] for j in range(n_features)) + b1[h] for h in range(self.hidden_units)]
                a1 = [self._leaky_relu(z) for z in z1]
                z2 = sum(w2[h] * a1[h] for h in range(self.hidden_units)) + b2
                prob = self._sigmoid(z2)

                dz2 = prob - float(y)
                grad_b2 += dz2
                for h in range(self.hidden_units):
                    grad_w2[h] += dz2 * a1[h]
                    dz1 = dz2 * w2[h] * self._leaky_relu_grad(z1[h])
                    grad_b1[h] += dz1
                    for j in range(n_features):
                        grad_w1[h][j] += dz1 * x[j]

            step = self.learning_rate / n
            b2 -= step * grad_b2
            for h in range(self.hidden_units):
                w2[h] -= step * grad_w2[h]
                b1[h] -= step * grad_b1[h]
                for j in range(n_features):
                    w1[h][j] -= step * grad_w1[h][j]

        self.w1_ = w1
        self.b1_ = b1
        self.w2_ = w2
        self.b2_ = b2
        return self

    def predict_proba(self, records: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> list[float]:
        """Return positive-class probabilities without modifying fitted weights."""
        if self.w1_ is None or self.b1_ is None or self.w2_ is None:
            raise RuntimeError("Model must be fit on training data before calling predict")
        if not records:
            raise ValueError("Evaluation records cannot be empty")

        probs: list[float] = []
        n_features = IMAGE_HEIGHT * IMAGE_WIDTH
        for record in records:
            _, _, x, _ = _validate_image_record(record)
            z1 = [
                sum(self.w1_[h][j] * x[j] for j in range(n_features)) + self.b1_[h]
                for h in range(self.hidden_units)
            ]
            a1 = [self._leaky_relu(z) for z in z1]
            z2 = sum(self.w2_[h] * a1[h] for h in range(self.hidden_units)) + self.b2_
            probs.append(self._sigmoid(z2))
        return probs

    def predict(self, records: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> list[int]:
        return [1 if prob >= 0.5 else 0 for prob in self.predict_proba(records)]


def evaluate_predictions(records: list[dict[str, Any]] | tuple[dict[str, Any], ...], predictions: list[int]) -> dict[str, Any]:
    """Compute exact accuracy on a fixed split."""
    if len(records) != len(predictions) or len(records) == 0:
        raise ValueError("records and predictions must share the same non-zero length")
    y_true = [int(r["label"]) for r in records]
    correct = sum(1 for yt, yp in zip(y_true, predictions) if yt == yp)
    return {
        "record_ids": [r["record_id"] for r in records],
        "y_true": y_true,
        "y_pred": list(predictions),
        "accuracy": correct / len(y_true),
    }


def run_baseline_comparison(
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    split_groups: dict[str, list[str]],
    seed: int = 42,
) -> dict[str, Any]:
    """Fit both baseline and LeakyReLU model strictly on train and evaluate held-out splits."""
    splits = split_by_groups(records, split_groups)

    baseline = MajorityClassBaseline().fit(splits["train"])
    leaky_relu_model = LeakyReLUClassifier(seed=seed).fit(splits["train"])

    return {
        "splits": {name: [r["record_id"] for r in rows] for name, rows in splits.items()},
        "majority_baseline": {
            "is_naive_baseline": baseline.is_naive_baseline,
            "learned_majority_class": baseline.majority_class_,
            "train_class_counts": baseline.class_counts_,
            "validation": evaluate_predictions(splits["validation"], baseline.predict(splits["validation"])),
            "test": evaluate_predictions(splits["test"], baseline.predict(splits["test"])),
        },
        "leaky_relu_model": {
            "is_naive_baseline": leaky_relu_model.is_naive_baseline,
            "seed": seed,
            "alpha": leaky_relu_model.alpha,
            "validation": evaluate_predictions(splits["validation"], leaky_relu_model.predict(splits["validation"])),
            "test": evaluate_predictions(splits["test"], leaky_relu_model.predict(splits["test"])),
        },
    }


if __name__ == "__main__":
    from fixture import RECORDS, SPLIT_GROUPS

    report = run_baseline_comparison(RECORDS, SPLIT_GROUPS, seed=42)
    print("Splits:", report["splits"])
    print("Majority baseline (test):", report["majority_baseline"]["test"])
    print("LeakyReLU model (test):", report["leaky_relu_model"]["test"])
