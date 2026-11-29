"""CPU smoke test for axis-aligned decision stump splits (Chapter 6)."""

import csv
import math
import random
from pathlib import Path

SEED = 42
MAX_SAMPLES = 32
MAX_STEPS = 20
FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"
REQUIRED_COLUMNS = ("record_id", "group_id", "x1", "x2", "label")

SPLIT_GROUPS = {
    "train": ("g1", "g2"),
    "val": ("g3",),
    "test": ("g4",),
}


def load_fixture(csv_path=FIXTURE_PATH):
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Fixture CSV is empty.")
        missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        rows = []
        seen_ids = set()
        for raw in reader:
            rec_id = (raw.get("record_id") or "").strip()
            grp_id = (raw.get("group_id") or "").strip()
            if not rec_id or not grp_id:
                raise ValueError("record_id and group_id must be non-empty strings.")
            if rec_id in seen_ids:
                raise ValueError(f"Duplicate record_id: {rec_id}")
            seen_ids.add(rec_id)

            try:
                x1 = float(raw["x1"])
                x2 = float(raw["x2"])
                label = int(raw["label"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric field in row {rec_id}") from exc

            if not (math.isfinite(x1) and math.isfinite(x2)):
                raise ValueError(f"Non-finite feature value in row {rec_id}")
            if label not in (0, 1):
                raise ValueError(f"Binary label expected in row {rec_id}, got {label}")

            rows.append(
                {
                    "record_id": rec_id,
                    "group_id": grp_id,
                    "x1": x1,
                    "x2": x2,
                    "label": label,
                }
            )

    validate_rows(rows)
    return rows


def validate_rows(rows):
    if not rows:
        raise ValueError("Dataset cannot be empty.")
    if len(rows) > MAX_SAMPLES:
        raise ValueError(
            f"Sample count {len(rows)} exceeds smoke-test cap of {MAX_SAMPLES}."
        )
    seen = set()
    for row in rows:
        for key in REQUIRED_COLUMNS:
            if key not in row:
                raise ValueError(f"Row missing required field: {key}")
        if row["record_id"] in seen:
            raise ValueError(f"Duplicate record_id: {row['record_id']}")
        seen.add(row["record_id"])
        if not (math.isfinite(float(row["x1"])) and math.isfinite(float(row["x2"]))):
            raise ValueError(f"Non-finite feature in {row['record_id']}")
        if row["label"] not in (0, 1):
            raise ValueError(f"Label must be 0 or 1 in {row['record_id']}")


def make_stratified_split(rows, split_groups=SPLIT_GROUPS):
    validate_rows(rows)
    group_to_split = {}
    for split_name, groups in split_groups.items():
        for grp in groups:
            if grp in group_to_split:
                raise ValueError(f"Group {grp} assigned to multiple splits.")
            group_to_split[grp] = split_name

    splits = {"train": [], "val": [], "test": []}
    for row in rows:
        grp = row["group_id"]
        if grp not in group_to_split:
            raise ValueError(f"Unassigned group_id: {grp}")
        splits[group_to_split[grp]].append(row)

    for name, subset in splits.items():
        if not subset:
            raise ValueError(f"Split '{name}' is empty.")
        classes = {r["label"] for r in subset}
        if classes != {0, 1}:
            raise ValueError(f"Split '{name}' is not stratified across both classes.")

    return splits


def rotate_point(x1, x2, angle_deg):
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return (x1 * c - x2 * s, x1 * s + x2 * c)


def _gini(labels):
    n = len(labels)
    if n == 0:
        return 0.0
    p1 = sum(labels) / n
    p0 = 1.0 - p1
    return 1.0 - (p0 * p0 + p1 * p1)


def _smoothed_probs(labels):
    # Laplace smoothing keeps log-loss strictly finite on tiny splits.
    n = len(labels)
    n1 = sum(labels)
    p1 = (n1 + 0.5) / (n + 1.0)
    return [1.0 - p1, p1]


def fit_decision_stump(train_rows, seed=SEED, max_steps=MAX_STEPS, angle_deg=0.0):
    validate_rows(train_rows)
    if max_steps < 1 or max_steps > MAX_STEPS:
        raise ValueError(f"max_steps must be in 1..{MAX_STEPS}, got {max_steps}")

    rng = random.Random(seed)
    coords = [rotate_point(r["x1"], r["x2"], angle_deg) for r in train_rows]
    labels = [r["label"] for r in train_rows]

    candidates = []
    for feat_idx in (0, 1):
        unique_vals = sorted({pt[feat_idx] for pt in coords})
        for i in range(len(unique_vals) - 1):
            midpoint = 0.5 * (unique_vals[i] + unique_vals[i + 1])
            candidates.append((feat_idx, midpoint))

    if not candidates:
        return fit_constant_baseline(train_rows, seed=seed)

    # Shuffle candidate order with fixed seed when truncating to max_steps,
    # while breaking score ties deterministically by (feat_idx, threshold).
    if len(candidates) > max_steps:
        candidates = rng.sample(candidates, max_steps)

    best = None
    steps_used = 0
    n_total = len(train_rows)

    for feat_idx, threshold in candidates:
        steps_used += 1
        left_labels = [y for pt, y in zip(coords, labels) if pt[feat_idx] <= threshold]
        right_labels = [y for pt, y in zip(coords, labels) if pt[feat_idx] > threshold]
        weighted_gini = (
            (len(left_labels) / n_total) * _gini(left_labels)
            + (len(right_labels) / n_total) * _gini(right_labels)
        )
        key = (round(weighted_gini, 12), feat_idx, threshold)
        if best is None or key < best["key"]:
            best = {
                "key": key,
                "feature_index": feat_idx,
                "threshold": threshold,
                "gini": weighted_gini,
                "left_probs": _smoothed_probs(left_labels),
                "right_probs": _smoothed_probs(right_labels),
            }

    return {
        "model_type": "axis_decision_stump",
        "is_naive_baseline": False,
        "seed": seed,
        "angle_deg": float(angle_deg),
        "epochs": 1,
        "step_count": steps_used,
        "feature_index": best["feature_index"],
        "threshold": best["threshold"],
        "train_gini": best["gini"],
        "left_probs": best["left_probs"],
        "right_probs": best["right_probs"],
    }


def fit_constant_baseline(train_rows, seed=SEED):
    validate_rows(train_rows)
    labels = [r["label"] for r in train_rows]
    probs = _smoothed_probs(labels)
    majority_class = 1 if sum(labels) > (len(labels) / 2.0) else 0
    return {
        "model_type": "constant_majority_baseline",
        "is_naive_baseline": True,
        "seed": seed,
        "angle_deg": 0.0,
        "epochs": 1,
        "step_count": 1,
        "majority_class": majority_class,
        "probs": probs,
    }


def predict_proba(model, rows):
    validate_rows(rows)
    if model.get("is_naive_baseline"):
        p = list(model["probs"])
        return [list(p) for _ in rows]

    feat_idx = model["feature_index"]
    threshold = model["threshold"]
    angle_deg = model["angle_deg"]
    out = []
    for row in rows:
        pt = rotate_point(row["x1"], row["x2"], angle_deg)
        probs = model["left_probs"] if pt[feat_idx] <= threshold else model["right_probs"]
        out.append(list(probs))
    return out


def predict(model, rows):
    probs = predict_proba(model, rows)
    if model.get("is_naive_baseline"):
        cls = int(model["majority_class"])
        return [cls for _ in rows]
    return [1 if p[1] >= 0.5 else 0 for p in probs]


def binary_log_loss(labels, probs):
    if len(labels) != len(probs) or not labels:
        raise ValueError("labels and probs must have the same non-zero length.")
    total = 0.0
    for y, p in zip(labels, probs):
        py = p[1] if y == 1 else p[0]
        py = min(max(py, 1e-12), 1.0 - 1e-12)
        total -= math.log(py)
    loss = total / len(labels)
    if not math.isfinite(loss):
        raise ValueError("Computed non-finite log loss.")
    return loss


def run_smoke_test(csv_path=FIXTURE_PATH, seed=SEED, max_steps=MAX_STEPS, angle_deg=0.0, naive=False):
    rows = load_fixture(csv_path)
    splits = make_stratified_split(rows)

    if naive:
        model = fit_constant_baseline(splits["train"], seed=seed)
    else:
        model = fit_decision_stump(
            splits["train"], seed=seed, max_steps=max_steps, angle_deg=angle_deg
        )

    metrics = {}
    for split_name, subset in splits.items():
        probs = predict_proba(model, subset)
        preds = predict(model, subset)
        y_true = [r["label"] for r in subset]
        loss = binary_log_loss(y_true, probs)
        metrics[split_name] = {
            "record_ids": [r["record_id"] for r in subset],
            "labels": y_true,
            "predictions": preds,
            "probabilities": [[round(v, 6) for v in row_p] for row_p in probs],
            "pred_shape": [len(preds)],
            "proba_shape": [len(probs), len(probs[0])],
            "log_loss": round(loss, 6),
        }

    return {
        "data_source": "synthetic_smoke_fixture_only",
        "disclaimer": (
            "Synthetic 8-row fixture for CPU pipeline verification only; "
            "not real observations and not evidence of real-world performance."
        ),
        "sample_count": len(rows),
        "model": {
            "model_type": model["model_type"],
            "is_naive_baseline": model["is_naive_baseline"],
            "seed": model["seed"],
            "angle_deg": model["angle_deg"],
            "epochs": model["epochs"],
            "step_count": model["step_count"],
        },
        "splits": metrics,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_smoke_test(), indent=2))
