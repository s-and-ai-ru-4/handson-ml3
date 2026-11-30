"""R33-T046: Reproducible configuration for Chapter 6 Decision Trees (High Variance).

Bounded offline, CPU-only teaching component using Python standard library only.
The synthetic 8-row fixture is strictly for pipeline verification and is NOT
derived from any real-world or clinical dataset.
"""

from __future__ import annotations

import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0.0"
VALID_FEATURES = ("x1", "x2")
VALID_CRITERIA = ("gini",)
VALID_SPLITTERS = ("best", "random")
REQUIRED_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "seed",
        "feature_ordering",
        "split_ids",
        "algorithm_settings",
    }
)
REQUIRED_SPLIT_KEYS = frozenset({"train", "val", "test"})
REQUIRED_ALGO_KEYS = frozenset(
    {
        "model_type",
        "criterion",
        "splitter",
        "max_depth",
        "min_samples_split",
        "min_samples_leaf",
    }
)
FIXTURE_DISCLAIMER = (
    "Synthetic 8-row classification fixture for pipeline verification only; "
    "not observations from the named real dataset and not evidence of "
    "real-world or clinical performance."
)


class ConfigurationError(ValueError):
    """Raised when a configuration or input fails validation."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def load_fixture(csv_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Load and validate the 8-row synthetic classification fixture."""
    path = Path(csv_path) if csv_path is not None else Path(__file__).resolve().parent / "fixture.csv"
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        expected_cols = ["record_id", "group_id", "x1", "x2", "label"]
        if reader.fieldnames != expected_cols:
            raise ConfigurationError(f"Expected CSV columns {expected_cols}, got {reader.fieldnames}")
        for raw in reader:
            record_id = (raw.get("record_id") or "").strip()
            group_id = (raw.get("group_id") or "").strip()
            if not record_id or record_id in seen_ids:
                raise ConfigurationError(f"Invalid or duplicate record_id: {record_id!r}")
            if not group_id:
                raise ConfigurationError(f"Missing group_id for record {record_id!r}")
            seen_ids.add(record_id)
            rows.append(
                {
                    "record_id": record_id,
                    "group_id": group_id,
                    "x1": float(raw["x1"]),
                    "x2": float(raw["x2"]),
                    "label": int(raw["label"]),
                }
            )
    if not rows:
        raise ConfigurationError("Fixture cannot be empty")
    return rows


def default_config() -> dict[str, Any]:
    """Return the canonical serializable configuration for the 8-row fixture."""
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": 42,
        "feature_ordering": ["x1", "x2"],
        "split_ids": {
            "train": ["r1", "r4", "r5", "r8"],
            "val": ["r2", "r6"],
            "test": ["r3", "r7"],
        },
        "algorithm_settings": {
            "model_type": "decision_tree_gini",
            "criterion": "gini",
            "splitter": "best",
            "max_depth": 1,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
        },
    }


def validate_config(config: Any, known_records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Strictly validate configuration schema, types, and semantic consistency."""
    if not isinstance(config, dict):
        raise ConfigurationError("Configuration must be a JSON object/dict")

    keys = set(config.keys())
    unknown = sorted(keys - REQUIRED_TOP_LEVEL_KEYS)
    missing = sorted(REQUIRED_TOP_LEVEL_KEYS - keys)
    if unknown:
        raise ConfigurationError(f"Unknown configuration field(s): {unknown}")
    if missing:
        raise ConfigurationError(f"Missing required configuration field(s): {missing}")

    if config["schema_version"] != SCHEMA_VERSION:
        raise ConfigurationError(
            f"Unsupported schema_version {config['schema_version']!r}; expected {SCHEMA_VERSION!r}"
        )

    seed = config["seed"]
    if not _is_int(seed) or seed < 0:
        raise ConfigurationError(f"seed must be a non-negative integer, got {seed!r}")

    feature_ordering = config["feature_ordering"]
    if not isinstance(feature_ordering, list) or not feature_ordering:
        raise ConfigurationError("feature_ordering must be a non-empty list")
    if len(set(feature_ordering)) != len(feature_ordering):
        raise ConfigurationError(f"Duplicate feature in feature_ordering: {feature_ordering!r}")
    for feat in feature_ordering:
        if feat not in VALID_FEATURES:
            raise ConfigurationError(f"Unsupported feature {feat!r}; allowed: {VALID_FEATURES}")

    split_ids = config["split_ids"]
    if not isinstance(split_ids, dict):
        raise ConfigurationError("split_ids must be a dict")
    split_keys = set(split_ids.keys())
    if split_keys != REQUIRED_SPLIT_KEYS:
        raise ConfigurationError(
            f"split_ids keys must be {sorted(REQUIRED_SPLIT_KEYS)}, got {sorted(split_keys)}"
        )

    seen_split_records: set[str] = set()
    for split_name in ("train", "val", "test"):
        ids = split_ids[split_name]
        if not isinstance(ids, list) or not ids:
            raise ConfigurationError(f"split_ids[{split_name!r}] must be a non-empty list")
        for rid in ids:
            if not isinstance(rid, str) or not rid.strip():
                raise ConfigurationError(f"Invalid record_id {rid!r} in split {split_name!r}")
            if rid in seen_split_records:
                raise ConfigurationError(f"Contradictory split assignment: duplicate record_id {rid!r}")
            seen_split_records.add(rid)

    if known_records is not None:
        by_id = {row["record_id"]: row for row in known_records}
        unknown_ids = sorted(seen_split_records - set(by_id.keys()))
        if unknown_ids:
            raise ConfigurationError(f"split_ids references unknown record_id(s): {unknown_ids}")
        # Enforce group-disjoint splits so no group leaks across train/val/test.
        group_to_split: dict[str, str] = {}
        for split_name in ("train", "val", "test"):
            for rid in split_ids[split_name]:
                gid = by_id[rid]["group_id"]
                prev_split = group_to_split.get(gid)
                if prev_split is not None and prev_split != split_name:
                    raise ConfigurationError(
                        f"Contradictory group split: group {gid!r} spans {prev_split!r} and {split_name!r}"
                    )
                group_to_split[gid] = split_name

    algo = config["algorithm_settings"]
    if not isinstance(algo, dict):
        raise ConfigurationError("algorithm_settings must be a dict")
    algo_keys = set(algo.keys())
    unknown_algo = sorted(algo_keys - REQUIRED_ALGO_KEYS)
    missing_algo = sorted(REQUIRED_ALGO_KEYS - algo_keys)
    if unknown_algo:
        raise ConfigurationError(f"Unknown algorithm_settings field(s): {unknown_algo}")
    if missing_algo:
        raise ConfigurationError(f"Missing algorithm_settings field(s): {missing_algo}")

    if algo["model_type"] != "decision_tree_gini":
        raise ConfigurationError(f"Unsupported model_type: {algo['model_type']!r}")
    if algo["criterion"] not in VALID_CRITERIA:
        raise ConfigurationError(f"Unsupported criterion: {algo['criterion']!r}")
    if algo["splitter"] not in VALID_SPLITTERS:
        raise ConfigurationError(f"Unsupported splitter: {algo['splitter']!r}")
    for int_param in ("max_depth", "min_samples_split", "min_samples_leaf"):
        if not _is_int(algo[int_param]) or algo[int_param] < 1:
            raise ConfigurationError(f"{int_param} must be an integer >= 1, got {algo[int_param]!r}")
    if algo["min_samples_split"] < 2:
        raise ConfigurationError("min_samples_split must be >= 2")
    if algo["min_samples_split"] < 2 * algo["min_samples_leaf"]:
        raise ConfigurationError(
            "Contradictory algorithm_settings: min_samples_split must be >= 2 * min_samples_leaf"
        )

    return json.loads(json.dumps(config))


def save_config(config: dict[str, Any], path: Path | str, known_records: list[dict[str, Any]] | None = None) -> Path:
    """Validate and serialize configuration to a JSON file."""
    validated = validate_config(config, known_records=known_records)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(validated, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_config(path: Path | str, known_records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Load JSON configuration from disk and validate it."""
    in_path = Path(path)
    try:
        raw = json.loads(in_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigurationError(f"Invalid JSON configuration: {exc}") from exc
    return validate_config(raw, known_records=known_records)


def build_splits(
    records: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Materialize deterministic train/val/test splits from validated config."""
    validated = validate_config(config, known_records=records)
    by_id = {row["record_id"]: row for row in records}
    return {
        split_name: [dict(by_id[rid]) for rid in validated["split_ids"][split_name]]
        for split_name in ("train", "val", "test")
    }


def validate_feature_matrix(
    records: list[dict[str, Any]],
    feature_ordering: list[str],
) -> list[list[float]]:
    """Extract and validate feature matrix matching configured feature_ordering."""
    if not isinstance(records, list) or not records:
        raise ConfigurationError("Input records must be a non-empty list")
    expected_len = len(feature_ordering)
    matrix: list[list[float]] = []
    for idx, row in enumerate(records):
        if not isinstance(row, dict):
            raise ConfigurationError(f"Record at index {idx} must be a dict")
        if "features" in row:
            raw_vec = row["features"]
            if not isinstance(raw_vec, list) or len(raw_vec) != expected_len:
                raise ConfigurationError(
                    f"Incompatible input shape at index {idx}: expected {expected_len} features, "
                    f"got {len(raw_vec) if isinstance(raw_vec, list) else type(raw_vec).__name__}"
                )
            vec = []
            for v in raw_vec:
                if not _is_number(v):
                    raise ConfigurationError(f"Non-numeric feature value {v!r} at index {idx}")
                vec.append(float(v))
            matrix.append(vec)
        else:
            vec = []
            for feat in feature_ordering:
                if feat not in row:
                    raise ConfigurationError(
                        f"Incompatible input shape at index {idx}: missing feature {feat!r}"
                    )
                val = row[feat]
                if not _is_number(val):
                    raise ConfigurationError(f"Non-numeric feature {feat!r}={val!r} at index {idx}")
                vec.append(float(val))
            matrix.append(vec)
    return matrix


def _gini(labels: list[int]) -> float:
    if not labels:
        return 0.0
    n = len(labels)
    p1 = sum(1 for y in labels if y == 1) / n
    p0 = 1.0 - p1
    return 1.0 - (p0 * p0 + p1 * p1)


def _fit_node(
    X: list[list[float]],
    y: list[int],
    feature_ordering: list[str],
    algo: dict[str, Any],
    rng: random.Random,
    depth: int,
) -> dict[str, Any]:
    majority = 1 if sum(y) >= (len(y) / 2.0) else 0
    if (
        depth >= algo["max_depth"]
        or len(y) < algo["min_samples_split"]
        or len(set(y)) <= 1
    ):
        return {"is_leaf": True, "prediction": majority, "samples": len(y)}

    parent_gini = _gini(y)
    candidates: list[tuple[float, int, str, float, list[int], list[int]]] = []
    n_features = len(feature_ordering)
    feat_indices = list(range(n_features))
    rng.shuffle(feat_indices)

    for f_idx in feat_indices:
        vals = sorted({row[f_idx] for row in X})
        for i in range(len(vals) - 1):
            threshold = 0.5 * (vals[i] + vals[i + 1])
            left_idx = [j for j, row in enumerate(X) if row[f_idx] <= threshold]
            right_idx = [j for j, row in enumerate(X) if row[f_idx] > threshold]
            if (
                len(left_idx) < algo["min_samples_leaf"]
                or len(right_idx) < algo["min_samples_leaf"]
            ):
                continue
            left_y = [y[j] for j in left_idx]
            right_y = [y[j] for j in right_idx]
            weighted = (len(left_y) * _gini(left_y) + len(right_y) * _gini(right_y)) / len(y)
            gain = parent_gini - weighted
            candidates.append((gain, f_idx, feature_ordering[f_idx], threshold, left_idx, right_idx))

    if not candidates:
        return {"is_leaf": True, "prediction": majority, "samples": len(y)}

    if algo["splitter"] == "random":
        chosen = rng.choice(candidates)
    else:
        max_gain = max(c[0] for c in candidates)
        best_ties = [c for c in candidates if abs(c[0] - max_gain) <= 1e-12]
        chosen = rng.choice(best_ties)

    _, f_idx, feat_name, threshold, left_idx, right_idx = chosen
    return {
        "is_leaf": False,
        "feature_index": f_idx,
        "feature_name": feat_name,
        "threshold": threshold,
        "left": _fit_node(
            [X[j] for j in left_idx],
            [y[j] for j in left_idx],
            feature_ordering,
            algo,
            rng,
            depth + 1,
        ),
        "right": _fit_node(
            [X[j] for j in right_idx],
            [y[j] for j in right_idx],
            feature_ordering,
            algo,
            rng,
            depth + 1,
        ),
    }


def train_from_config(train_records: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """Train a deterministic Gini decision tree on training records only."""
    validated = validate_config(config)
    feature_ordering = validated["feature_ordering"]
    X_train = validate_feature_matrix(train_records, feature_ordering)
    y_train = [int(r["label"]) for r in train_records]
    rng = random.Random(validated["seed"])
    tree = _fit_node(X_train, y_train, feature_ordering, validated["algorithm_settings"], rng, depth=0)
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": validated["seed"],
        "feature_ordering": list(feature_ordering),
        "tree": tree,
    }


def _predict_row(tree: dict[str, Any], vec: list[float]) -> int:
    node = tree
    while not node["is_leaf"]:
        if vec[node["feature_index"]] <= node["threshold"]:
            node = node["left"]
        else:
            node = node["right"]
    return int(node["prediction"])


def predict(model: dict[str, Any], records: list[dict[str, Any]]) -> list[int]:
    """Predict binary labels after enforcing configured feature ordering and shape."""
    X = validate_feature_matrix(records, model["feature_ordering"])
    return [_predict_row(model["tree"], vec) for vec in X]


def run_pipeline(config: dict[str, Any], records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Run full train/val/test evaluation from a validated configuration."""
    data = records if records is not None else load_fixture()
    validated = validate_config(config, known_records=data)
    splits = build_splits(data, validated)
    model = train_from_config(splits["train"], validated)

    split_predictions: dict[str, dict[str, int]] = {}
    split_accuracies: dict[str, float] = {}
    for split_name in ("train", "val", "test"):
        rows = splits[split_name]
        preds = predict(model, rows)
        split_predictions[split_name] = {row["record_id"]: pred for row, pred in zip(rows, preds)}
        correct = sum(1 for row, pred in zip(rows, preds) if pred == row["label"])
        split_accuracies[split_name] = correct / len(rows)

    return {
        "is_synthetic_pipeline_verification": True,
        "disclaimer": FIXTURE_DISCLAIMER,
        "python_version": sys.version.split()[0],
        "config": validated,
        "split_ids": validated["split_ids"],
        "tree": model["tree"],
        "split_predictions": split_predictions,
        "split_accuracies": split_accuracies,
    }
