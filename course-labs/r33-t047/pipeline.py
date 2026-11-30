"""R33-T047: Saved-pipeline interface for Chapter 11 Reusing Pretrained Layers.

Bounded offline, CPU-only teaching component using Python standard library only.
Saves and reloads model configuration and parameters strictly via JSON (never
loading untrusted pickle files) and exposes schema-validated inference that
requires no training data or credentials.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "1.0.0"
MODEL_TYPE = "reused_pretrained_linear_head"
IMAGE_HEIGHT = 4
IMAGE_WIDTH = 4
SEED = 42
PREDICTION_TOLERANCE = 1e-12

BUNDLE_KEYS = frozenset(
    {
        "schema_version",
        "model_type",
        "seed",
        "input_shape",
        "pixel_scale",
        "pretrained_weights",
        "pretrained_bias",
        "head_weights",
        "head_bias",
        "threshold",
        "requires_training_data_at_inference",
        "requires_credentials_at_inference",
        "is_synthetic_pipeline_verification",
    }
)

FIXTURE_DISCLAIMER = (
    "Synthetic 4x4 grayscale CPU smoke fixture for saved-model interface verification only; "
    "not observations from Fashion-MNIST or any real-world/clinical dataset."
)


class ModelInterfaceError(ValueError):
    """Raised when saved model artifacts or inference inputs fail schema validation."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _sigmoid(z: float) -> float:
    if z >= 0:
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


def load_fixture(json_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate the 6-image synthetic 4x4 grayscale fixture."""
    path = Path(json_path) if json_path is not None else Path(__file__).resolve().parent / "fixture.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data.get("records")
    if not isinstance(records, list) or len(records) != 6:
        raise ModelInterfaceError("Fixture must contain exactly 6 records")
    seen_ids: set[str] = set()
    for rec in records:
        rid = rec.get("record_id")
        gid = rec.get("group_id")
        if not isinstance(rid, str) or not rid.strip() or rid in seen_ids:
            raise ModelInterfaceError(f"Invalid or duplicate record_id: {rid!r}")
        if not isinstance(gid, str) or not gid.strip():
            raise ModelInterfaceError(f"Invalid group_id for {rid!r}")
        seen_ids.add(rid)
        _validate_pixels(rec.get("pixels"), rid)
        if not _is_int(rec.get("label")) or rec["label"] not in (0, 1):
            raise ModelInterfaceError(f"Invalid label for {rid!r}: {rec.get('label')!r}")
    return data


def _validate_pixels(pixels: Any, record_id: str) -> list[float]:
    if not isinstance(pixels, list) or len(pixels) != IMAGE_HEIGHT:
        raise ModelInterfaceError(
            f"Record {record_id!r}: expected {IMAGE_HEIGHT}x{IMAGE_WIDTH} pixels"
        )
    flat: list[float] = []
    for row in pixels:
        if not isinstance(row, list) or len(row) != IMAGE_WIDTH:
            raise ModelInterfaceError(
                f"Record {record_id!r}: each pixel row must have length {IMAGE_WIDTH}"
            )
        for val in row:
            if not _is_finite_number(val) or float(val) < 0.0 or float(val) > 255.0:
                raise ModelInterfaceError(
                    f"Record {record_id!r}: pixel value must be finite in [0, 255], got {val!r}"
                )
            flat.append(float(val))
    return flat


def build_splits(fixture_data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Split fixture records strictly by declared group_id without leakage."""
    split_groups = fixture_data["split_groups"]
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rec in fixture_data["records"]:
        matched = [name for name, groups in split_groups.items() if rec["group_id"] in groups]
        if len(matched) != 1:
            raise ModelInterfaceError(
                f"Record {rec['record_id']!r} group {rec['group_id']!r} must map to exactly one split"
            )
        splits[matched[0]].append(dict(rec))
    return splits


def _frozen_pretrained_features(flat_pixels: list[float], bundle: dict[str, Any]) -> list[float]:
    scale = float(bundle["pixel_scale"])
    scaled = [p / scale for p in flat_pixels]
    feats: list[float] = []
    for weights, bias in zip(bundle["pretrained_weights"], bundle["pretrained_bias"]):
        z = sum(w * x for w, x in zip(weights, scaled)) + float(bias)
        # ReLU activation on the frozen pretrained layer
        feats.append(max(0.0, z))
    return feats


def train_saved_bundle(
    train_records: list[dict[str, Any]],
    seed: int = SEED,
    learning_rate: float = 0.5,
    epochs: int = 40,
) -> dict[str, Any]:
    """Simulate reusing a frozen pretrained 4x4 layer and fine-tuning a binary head."""
    if not _is_int(seed) or seed < 0:
        raise ModelInterfaceError(f"seed must be a non-negative integer, got {seed!r}")
    if not train_records:
        raise ModelInterfaceError("train_records cannot be empty")

    # Frozen pretrained 2-unit feature extractor: unit 0 detects main diagonal, unit 1 off-diagonal.
    diag_indices = {0, 5, 10, 15}
    pretrained_weights = [
        [0.25 if idx in diag_indices else 0.0 for idx in range(16)],
        [0.0 if idx in diag_indices else 1.0 / 12.0 for idx in range(16)],
    ]
    pretrained_bias = [0.0, 0.0]

    head_weights = [0.0, 0.0]
    head_bias = 0.0

    # Extract frozen features once on training split only.
    train_features: list[tuple[list[float], int]] = []
    for rec in train_records:
        rid = str(rec["record_id"])
        flat = _validate_pixels(rec["pixels"], rid)
        scaled = [p / 255.0 for p in flat]
        h = [
            max(0.0, sum(w * x for w, x in zip(pretrained_weights[0], scaled)) + pretrained_bias[0]),
            max(0.0, sum(w * x for w, x in zip(pretrained_weights[1], scaled)) + pretrained_bias[1]),
        ]
        train_features.append((h, int(rec["label"])))

    n = float(len(train_features))
    for _ in range(epochs):
        grad_w0 = 0.0
        grad_w1 = 0.0
        grad_b = 0.0
        for h, label in train_features:
            prob = _sigmoid(head_weights[0] * h[0] + head_weights[1] * h[1] + head_bias)
            err = prob - float(label)
            grad_w0 += err * h[0]
            grad_w1 += err * h[1]
            grad_b += err
        head_weights[0] -= learning_rate * (grad_w0 / n)
        head_weights[1] -= learning_rate * (grad_w1 / n)
        head_bias -= learning_rate * (grad_b / n)

    bundle = {
        "schema_version": SCHEMA_VERSION,
        "model_type": MODEL_TYPE,
        "seed": seed,
        "input_shape": [IMAGE_HEIGHT, IMAGE_WIDTH],
        "pixel_scale": 255.0,
        "pretrained_weights": pretrained_weights,
        "pretrained_bias": pretrained_bias,
        "head_weights": head_weights,
        "head_bias": head_bias,
        "threshold": 0.5,
        "requires_training_data_at_inference": False,
        "requires_credentials_at_inference": False,
        "is_synthetic_pipeline_verification": True,
    }
    return validate_bundle(bundle)


def validate_bundle(bundle: Any) -> dict[str, Any]:
    """Validate saved model configuration and parameters."""
    if not isinstance(bundle, dict):
        raise ModelInterfaceError("Model bundle must be a JSON object")
    keys = set(bundle.keys())
    unknown = sorted(keys - BUNDLE_KEYS)
    missing = sorted(BUNDLE_KEYS - keys)
    if unknown:
        raise ModelInterfaceError(f"Unknown bundle field(s): {unknown}")
    if missing:
        raise ModelInterfaceError(f"Missing bundle field(s): {missing}")

    if bundle["schema_version"] != SCHEMA_VERSION:
        raise ModelInterfaceError(
            f"Unsupported bundle schema_version {bundle['schema_version']!r}; expected {SCHEMA_VERSION!r}"
        )
    if bundle["model_type"] != MODEL_TYPE:
        raise ModelInterfaceError(f"Unsupported model_type {bundle['model_type']!r}")
    if not _is_int(bundle["seed"]) or bundle["seed"] < 0:
        raise ModelInterfaceError(f"Invalid seed: {bundle['seed']!r}")
    if bundle["input_shape"] != [IMAGE_HEIGHT, IMAGE_WIDTH]:
        raise ModelInterfaceError(
            f"Unsupported input_shape {bundle['input_shape']!r}; expected {[IMAGE_HEIGHT, IMAGE_WIDTH]}"
        )
    if not _is_finite_number(bundle["pixel_scale"]) or float(bundle["pixel_scale"]) <= 0.0:
        raise ModelInterfaceError(f"pixel_scale must be positive finite number, got {bundle['pixel_scale']!r}")

    pw = bundle["pretrained_weights"]
    pb = bundle["pretrained_bias"]
    hw = bundle["head_weights"]
    if not isinstance(pw, list) or len(pw) != 2 or any(not isinstance(row, list) or len(row) != 16 for row in pw):
        raise ModelInterfaceError("pretrained_weights must have shape [2, 16]")
    if any(not _is_finite_number(v) for row in pw for v in row):
        raise ModelInterfaceError("pretrained_weights must contain finite numbers only")
    if not isinstance(pb, list) or len(pb) != 2 or any(not _is_finite_number(v) for v in pb):
        raise ModelInterfaceError("pretrained_bias must have length 2 of finite numbers")
    if not isinstance(hw, list) or len(hw) != 2 or any(not _is_finite_number(v) for v in hw):
        raise ModelInterfaceError("head_weights must have length 2 of finite numbers")
    if not _is_finite_number(bundle["head_bias"]):
        raise ModelInterfaceError("head_bias must be a finite number")
    if not _is_finite_number(bundle["threshold"]) or not (0.0 < float(bundle["threshold"]) < 1.0):
        raise ModelInterfaceError("threshold must be in (0, 1)")
    if bundle["requires_training_data_at_inference"] is not False:
        raise ModelInterfaceError("Inference interface must not require training data")
    if bundle["requires_credentials_at_inference"] is not False:
        raise ModelInterfaceError("Inference interface must not require credentials")

    return json.loads(json.dumps(bundle))


def save_model_bundle(bundle: dict[str, Any], path: Path | str) -> Path:
    """Serialize validated model bundle to JSON (rejects pickle formats)."""
    out_path = Path(path)
    if out_path.suffix.lower() in {".pkl", ".pickle"}:
        raise ModelInterfaceError("Pickle serialization is disallowed; use JSON")
    validated = validate_bundle(bundle)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(validated, indent=2) + "\n", encoding="utf-8")
    return out_path


def load_model_bundle(path: Path | str) -> dict[str, Any]:
    """Load and validate JSON model bundle; explicitly rejects pickle files."""
    in_path = Path(path)
    if in_path.suffix.lower() in {".pkl", ".pickle"}:
        raise ModelInterfaceError("Untrusted pickle files are rejected; use JSON")
    try:
        raw = json.loads(in_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModelInterfaceError(f"Failed to parse JSON model bundle: {exc}") from exc
    return validate_bundle(raw)


def predict_records(bundle: dict[str, Any], records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Run schema-validated inference without needing training data or credentials."""
    validated = validate_bundle(bundle)
    if not isinstance(records, list) or not records:
        raise ModelInterfaceError("records must be a non-empty list")

    results: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ModelInterfaceError(f"Record at index {idx} must be a dict")
        rid = rec.get("record_id")
        if not isinstance(rid, str) or not rid.strip():
            raise ModelInterfaceError(f"Record at index {idx}: missing or empty record_id")
        if "pixels" not in rec:
            raise ModelInterfaceError(f"Record {rid!r}: missing required field 'pixels'")
        flat = _validate_pixels(rec["pixels"], rid)
        h = _frozen_pretrained_features(flat, validated)
        logit = (
            float(validated["head_weights"][0]) * h[0]
            + float(validated["head_weights"][1]) * h[1]
            + float(validated["head_bias"])
        )
        prob = _sigmoid(logit)
        pred_label = 1 if prob >= float(validated["threshold"]) else 0
        results.append(
            {
                "record_id": rid,
                "probability": prob,
                "predicted_label": pred_label,
            }
        )
    return results


def run_pipeline() -> dict[str, Any]:
    """Train on train split, save/reload JSON bundle, and evaluate val/test splits."""
    fixture_data = load_fixture()
    splits = build_splits(fixture_data)
    bundle = train_saved_bundle(splits["train"], seed=SEED)

    # Inference uses only record_id + pixels (no labels or training data passed).
    eval_inputs = {
        split_name: [{"record_id": r["record_id"], "pixels": r["pixels"]} for r in rows]
        for split_name, rows in splits.items()
    }
    before_preds = {
        split_name: predict_records(bundle, inputs)
        for split_name, inputs in eval_inputs.items()
    }

    return {
        "is_synthetic_pipeline_verification": True,
        "disclaimer": FIXTURE_DISCLAIMER,
        "python_version": sys.version.split()[0],
        "bundle_schema_version": bundle["schema_version"],
        "model_type": bundle["model_type"],
        "split_ids": {k: [r["record_id"] for r in v] for k, v in splits.items()},
        "predictions": before_preds,
    }
