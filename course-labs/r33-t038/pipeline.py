"""AdaBoost stump classifier and structured error-analysis report (Chapter 7)."""

import csv
import math
from pathlib import Path

SEED = 42
FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"
REQUIRED_COLUMNS = ("record_id", "group_id", "x1", "x2", "label")

SPLIT_BY_GROUP = {
    "train": ("grp_a", "grp_b"),
    "val": ("grp_c",),
    "test": ("grp_d",),
}

REASON_CATEGORIES = (
    "boundary_margin",
    "weak_ensemble_margin",
    "out_of_train_range",
    "injected_prediction_override",
)


def load_fixture(csv_path=FIXTURE_PATH):
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Empty CSV file.")
        missing = [c for c in REQUIRED_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing columns: {missing}")

        rows = []
        seen = set()
        for raw in reader:
            rec_id = (raw.get("record_id") or "").strip()
            grp_id = (raw.get("group_id") or "").strip()
            if not rec_id or not grp_id:
                raise ValueError("record_id and group_id must be non-empty.")
            if rec_id in seen:
                raise ValueError(f"Duplicate record_id: {rec_id}")
            seen.add(rec_id)

            x1 = float(raw["x1"])
            x2 = float(raw["x2"])
            label = int(raw["label"])
            if not (math.isfinite(x1) and math.isfinite(x2)):
                raise ValueError(f"Non-finite feature in {rec_id}")
            if label not in (0, 1):
                raise ValueError(f"Invalid binary label in {rec_id}: {label}")

            rows.append(
                {
                    "record_id": rec_id,
                    "group_id": grp_id,
                    "x1": x1,
                    "x2": x2,
                    "label": label,
                }
            )

    if not rows:
        raise ValueError("Fixture contains zero rows.")
    return rows


def split_fixture(rows, split_by_group=SPLIT_BY_GROUP):
    group_map = {}
    for split_name, groups in split_by_group.items():
        for g in groups:
            if g in group_map:
                raise ValueError(f"Group {g} appears in more than one split.")
            group_map[g] = split_name

    splits = {"train": [], "val": [], "test": []}
    for row in rows:
        grp = row["group_id"]
        if grp not in group_map:
            raise ValueError(f"Group {grp} not assigned to a split.")
        splits[group_map[grp]].append(row)

    for name, subset in splits.items():
        if not subset:
            raise ValueError(f"Split '{name}' has no rows.")
        if {r["label"] for r in subset} != {0, 1}:
            raise ValueError(f"Split '{name}' is missing one of the binary classes.")

    return splits


def _stump_predict_one(stump, row):
    val = row[stump["feature"]]
    pred = stump["left_class"] if val <= stump["threshold"] else (1 - stump["left_class"])
    return pred


def _fit_weighted_stump(train_rows, weights):
    best = None
    for feature in ("x1", "x2"):
        vals = sorted({r[feature] for r in train_rows})
        thresholds = (
            [0.5 * (vals[i] + vals[i + 1]) for i in range(len(vals) - 1)]
            if len(vals) > 1
            else [vals[0]]
        )
        for thr in thresholds:
            for left_cls in (0, 1):
                candidate = {
                    "feature": feature,
                    "threshold": thr,
                    "left_class": left_cls,
                }
                err = sum(
                    w
                    for r, w in zip(train_rows, weights)
                    if _stump_predict_one(candidate, r) != r["label"]
                )
                key = (round(err, 12), feature, thr, left_cls)
                if best is None or key < best[0]:
                    best = (key, err, candidate)
    return best[1], best[2]


def fit_adaboost(train_rows, n_estimators=3, learning_rate=0.5, seed=SEED):
    if not train_rows:
        raise ValueError("train_rows cannot be empty.")
    if n_estimators < 1:
        raise ValueError("n_estimators must be >= 1.")

    n = len(train_rows)
    weights = [1.0 / n] * n
    estimators = []

    for _ in range(n_estimators):
        err, stump = _fit_weighted_stump(train_rows, weights)
        clipped_err = min(max(err, 1e-6), 1.0 - 1e-6)
        alpha = learning_rate * 0.5 * math.log((1.0 - clipped_err) / clipped_err)

        updated = []
        for row, w in zip(train_rows, weights):
            correct = _stump_predict_one(stump, row) == row["label"]
            factor = math.exp(-alpha) if correct else math.exp(alpha)
            updated.append(w * factor)
        norm = sum(updated) or 1.0
        weights = [w / norm for w in updated]

        estimators.append({"stump": stump, "alpha": alpha})

    x1_vals = [r["x1"] for r in train_rows]
    return {
        "seed": seed,
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "estimators": estimators,
        "train_x1_min": min(x1_vals),
        "train_x1_max": max(x1_vals),
        "boundary_x1": estimators[0]["stump"]["threshold"],
    }


def score_and_predict(model, rows):
    total_alpha = sum(abs(e["alpha"]) for e in model["estimators"]) or 1.0
    margins = []
    preds = []
    for row in rows:
        signed_sum = 0.0
        for entry in model["estimators"]:
            vote = 1.0 if _stump_predict_one(entry["stump"], row) == 1 else -1.0
            signed_sum += entry["alpha"] * vote
        margin = signed_sum / total_alpha
        margins.append(margin)
        preds.append(1 if signed_sum >= 0.0 else 0)
    return preds, margins


def _classify_reason(row, margin, model):
    if row["x1"] < model["train_x1_min"] or row["x1"] > model["train_x1_max"]:
        return "out_of_train_range"
    if abs(row["x1"] - model["boundary_x1"]) <= 1.0:
        return "boundary_margin"
    return "weak_ensemble_margin"


def build_error_report(eval_rows, predictions, margins, model, inject_wrong_id=None):
    if not eval_rows:
        raise ValueError("eval_rows cannot be empty.")
    if len(eval_rows) != len(predictions) or len(eval_rows) != len(margins):
        raise ValueError("Length mismatch between eval_rows, predictions, and margins.")

    seen_ids = set()
    for r in eval_rows:
        if r["record_id"] in seen_ids:
            raise ValueError(f"Duplicate record_id in eval_rows: {r['record_id']}")
        seen_ids.add(r["record_id"])

    if inject_wrong_id is not None and inject_wrong_id not in seen_ids:
        raise ValueError(f"inject_wrong_id '{inject_wrong_id}' not present in eval_rows.")

    effective_preds = list(predictions)
    injected_ids = set()
    if inject_wrong_id is not None:
        for idx, row in enumerate(eval_rows):
            if row["record_id"] == inject_wrong_id:
                effective_preds[idx] = 1 - int(row["label"])
                injected_ids.add(inject_wrong_id)

    error_rows = []
    counts_by_reason = {}
    fp = 0
    fn = 0

    for row, pred, margin in zip(eval_rows, effective_preds, margins):
        expected = int(row["label"])
        predicted = int(pred)
        if predicted not in (0, 1):
            raise ValueError(f"Predicted label must be 0 or 1, got {predicted}")
        if predicted == expected:
            continue

        if expected == 0 and predicted == 1:
            fp += 1
        else:
            fn += 1

        reason = (
            "injected_prediction_override"
            if row["record_id"] in injected_ids
            else _classify_reason(row, margin, model)
        )
        if reason not in REASON_CATEGORIES:
            raise ValueError(f"Unknown reason category: {reason}")

        counts_by_reason[reason] = counts_by_reason.get(reason, 0) + 1
        error_rows.append(
            {
                "record_id": row["record_id"],
                "expected_value": expected,
                "predicted_value": predicted,
                "reason_category": reason,
            }
        )

    total = len(eval_rows)
    err_total = len(error_rows)
    return {
        "data_source": "synthetic_classification_fixture_only",
        "disclaimer": (
            "Synthetic 8-row fixture for error-report verification only; "
            "not real observations or evidence of real-world performance."
        ),
        "evaluated_record_ids": [r["record_id"] for r in eval_rows],
        "error_rows": error_rows,
        "summary": {
            "total_evaluated": total,
            "correct_count": total - err_total,
            "error_count": err_total,
            "false_positives": fp,
            "false_negatives": fn,
            "counts_by_reason": counts_by_reason,
        },
    }


def run_error_analysis(csv_path=FIXTURE_PATH, seed=SEED, inject_wrong_id="s3"):
    rows = load_fixture(csv_path)
    splits = split_fixture(rows)
    model = fit_adaboost(splits["train"], n_estimators=3, learning_rate=0.5, seed=seed)

    val_preds, val_margins = score_and_predict(model, splits["val"])
    val_report = build_error_report(splits["val"], val_preds, val_margins, model)

    test_preds, test_margins = score_and_predict(model, splits["test"])
    clean_test_report = build_error_report(
        splits["test"], test_preds, test_margins, model, inject_wrong_id=None
    )
    injected_test_report = build_error_report(
        splits["test"], test_preds, test_margins, model, inject_wrong_id=inject_wrong_id
    )

    return {
        "split_record_ids": {
            name: [r["record_id"] for r in subset] for name, subset in splits.items()
        },
        "val_report": val_report,
        "clean_test_report": clean_test_report,
        "injected_test_report": injected_test_report,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_error_analysis(), indent=2))
