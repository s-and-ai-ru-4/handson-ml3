"""R33-T050: Bounded CPU Smoke Run for Chapter 13 Putting Everything Together + Prefetching.

Bounded offline, CPU-only teaching component using Python standard library only.
Enforces smoke-test caps (<= 32 samples, fixed seed, <= 1 epoch, <= 20 update steps),
simulates deterministic shuffling, batching, and prefetching, and asserts finite
outputs/loss, expected prediction shapes, and recorded step count.
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import deque
from pathlib import Path
from typing import Any, Iterator

IMAGE_HEIGHT = 4
IMAGE_WIDTH = 4
FEATURE_DIM = IMAGE_HEIGHT * IMAGE_WIDTH
SEED = 42
MAX_SAMPLES = 32
MAX_EPOCHS = 1
MAX_STEPS = 20

FIXTURE_DISCLAIMER = (
    "Synthetic 4x4 grayscale CPU smoke fixture for bounded input-pipeline interface "
    "verification only; not real dataset observations or evidence of real-world or clinical performance."
)


class SmokeTestError(ValueError):
    """Raised when smoke-test bounds or record schemas are violated."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def _validate_and_flatten(record: Any) -> tuple[list[float], int]:
    if not isinstance(record, dict):
        raise SmokeTestError("Record must be a dict")
    rid = record.get("record_id")
    gid = record.get("group_id")
    if not isinstance(rid, str) or not rid.strip():
        raise SmokeTestError(f"Invalid record_id: {rid!r}")
    if not isinstance(gid, str) or not gid.strip():
        raise SmokeTestError(f"Record {rid!r}: invalid group_id: {gid!r}")
    pixels = record.get("pixels")
    if not isinstance(pixels, list) or len(pixels) != IMAGE_HEIGHT:
        raise SmokeTestError(f"Record {rid!r}: expected {IMAGE_HEIGHT}x{IMAGE_WIDTH} pixels")

    flat: list[float] = []
    for row in pixels:
        if not isinstance(row, list) or len(row) != IMAGE_WIDTH:
            raise SmokeTestError(f"Record {rid!r}: expected row width {IMAGE_WIDTH}")
        for px in row:
            if not _is_finite_number(px) or float(px) < 0.0 or float(px) > 255.0:
                raise SmokeTestError(f"Record {rid!r}: invalid pixel {px!r}")
            flat.append(float(px) / 255.0)

    label = record.get("label")
    if not _is_int(label) or label not in (0, 1):
        raise SmokeTestError(f"Record {rid!r}: label must be 0 or 1, got {label!r}")
    return flat, int(label)


def load_fixture(json_path: Path | str | None = None) -> dict[str, Any]:
    """Load and validate the 6-image synthetic 4x4 grayscale smoke fixture."""
    path = Path(json_path) if json_path is not None else Path(__file__).resolve().parent / "fixture.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    records = data.get("records")
    if not isinstance(records, list) or not records:
        raise SmokeTestError("Fixture records must be a non-empty list")
    if len(records) > MAX_SAMPLES:
        raise SmokeTestError(f"Smoke fixture exceeds MAX_SAMPLES={MAX_SAMPLES}")
    seen_ids: set[str] = set()
    for rec in records:
        _validate_and_flatten(rec)
        rid = rec["record_id"]
        if rid in seen_ids:
            raise SmokeTestError(f"Duplicate record_id: {rid!r}")
        seen_ids.add(rid)
    return data


def build_splits(fixture_data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Split records strictly by declared group_id."""
    split_groups = fixture_data["split_groups"]
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for rec in fixture_data["records"]:
        matched = [name for name, groups in split_groups.items() if rec["group_id"] in groups]
        if len(matched) != 1:
            raise SmokeTestError(f"Record {rec['record_id']!r} group mapping must be unique")
        splits[matched[0]].append(dict(rec))
    return splits


def iter_prefetched_batches(
    records: list[dict[str, Any]],
    batch_size: int = 1,
    shuffle: bool = False,
    seed: int = SEED,
    prefetch_buffer: int = 1,
) -> Iterator[list[tuple[str, list[float], int]]]:
    """Simulate tf.data shuffle -> map(scale) -> batch -> prefetch(buffer) on CPU."""
    if not records:
        raise SmokeTestError("records cannot be empty")
    if len(records) > MAX_SAMPLES:
        raise SmokeTestError(f"Sample count {len(records)} exceeds MAX_SAMPLES={MAX_SAMPLES}")
    if batch_size < 1:
        raise SmokeTestError("batch_size must be >= 1")
    if prefetch_buffer < 1:
        raise SmokeTestError("prefetch_buffer must be >= 1")

    ordered = [dict(r) for r in records]
    if shuffle:
        random.Random(seed).shuffle(ordered)

    preprocessed = []
    for rec in ordered:
        flat, label = _validate_and_flatten(rec)
        preprocessed.append((rec["record_id"], flat, label))

    raw_batches = [
        preprocessed[i : i + batch_size]
        for i in range(0, len(preprocessed), batch_size)
    ]

    # Bounded FIFO prefetch queue simulating overlap of preparation and consumption.
    queue: deque[list[tuple[str, list[float], int]]] = deque()
    batch_iter = iter(raw_batches)
    for _ in range(prefetch_buffer):
        nxt = next(batch_iter, None)
        if nxt is None:
            break
        queue.append(nxt)

    while queue:
        current = queue.popleft()
        nxt = next(batch_iter, None)
        if nxt is not None:
            queue.append(nxt)
        yield current


class ConstantBaselineModel:
    """Explicitly labelled naive constant baseline (predicts fixed probability 0.5)."""

    is_naive_baseline = True

    def __init__(self, constant_prob: float = 0.5) -> None:
        self.constant_prob = float(constant_prob)

    def predict_batch(self, features: list[list[float]]) -> list[float]:
        return [self.constant_prob for _ in features]


class TinyLogisticSmokeModel:
    """Tiny 16-feature CPU logistic classifier for bounded smoke-test interface checks."""

    is_naive_baseline = False

    def __init__(self, learning_rate: float = 0.5) -> None:
        self.weights = [0.0] * FEATURE_DIM
        self.bias = 0.0
        self.learning_rate = learning_rate

    def predict_proba_batch(self, features: list[list[float]]) -> list[float]:
        probs: list[float] = []
        for vec in features:
            if len(vec) != FEATURE_DIM:
                raise SmokeTestError(f"Expected feature vector length {FEATURE_DIM}, got {len(vec)}")
            z = sum(w * x for w, x in zip(self.weights, vec)) + self.bias
            probs.append(_sigmoid(z))
        return probs

    def train_step(self, features: list[list[float]], labels: list[int]) -> float:
        probs = self.predict_proba_batch(features)
        n = float(len(labels))
        eps = 1e-12
        loss = -sum(
            y * math.log(max(eps, p)) + (1 - y) * math.log(max(eps, 1.0 - p))
            for p, y in zip(probs, labels)
        ) / n

        grad_w = [0.0] * FEATURE_DIM
        grad_b = 0.0
        for vec, p, y in zip(features, probs, labels):
            err = p - float(y)
            grad_b += err
            for idx in range(FEATURE_DIM):
                grad_w[idx] += err * vec[idx]

        self.bias -= self.learning_rate * (grad_b / n)
        for idx in range(FEATURE_DIM):
            self.weights[idx] -= self.learning_rate * (grad_w[idx] / n)
        return loss


def run_smoke_test(
    epochs: int = 1,
    max_steps: int = MAX_STEPS,
    batch_size: int = 1,
    seed: int = SEED,
) -> dict[str, Any]:
    """Run bounded 1-epoch, <=20-step CPU smoke test across train/val/test."""
    if not _is_int(epochs) or epochs < 1 or epochs > MAX_EPOCHS:
        raise SmokeTestError(f"epochs must be in [1, {MAX_EPOCHS}], got {epochs!r}")
    if not _is_int(max_steps) or max_steps < 1 or max_steps > MAX_STEPS:
        raise SmokeTestError(f"max_steps must be in [1, {MAX_STEPS}], got {max_steps!r}")

    fixture = load_fixture()
    splits = build_splits(fixture)
    total_samples = len(fixture["records"])
    if total_samples > MAX_SAMPLES:
        raise SmokeTestError(f"Total samples {total_samples} exceeds MAX_SAMPLES={MAX_SAMPLES}")

    model = TinyLogisticSmokeModel(learning_rate=0.5)
    baseline = ConstantBaselineModel(constant_prob=0.5)

    step_losses: list[float] = []
    step_count = 0
    for epoch_idx in range(epochs):
        for batch in iter_prefetched_batches(
            splits["train"],
            batch_size=batch_size,
            shuffle=True,
            seed=seed + epoch_idx,
            prefetch_buffer=1,
        ):
            if step_count >= max_steps:
                break
            feats = [item[1] for item in batch]
            labels = [item[2] for item in batch]
            loss = model.train_step(feats, labels)
            if not math.isfinite(loss):
                raise SmokeTestError(f"Non-finite training loss encountered at step {step_count + 1}")
            step_losses.append(loss)
            step_count += 1

    if step_count == 0 or step_count > MAX_STEPS:
        raise SmokeTestError(f"Recorded step_count={step_count} outside [1, {MAX_STEPS}]")

    eval_results: dict[str, Any] = {}
    for split_name in ("val", "test"):
        split_rows = splits[split_name]
        all_ids: list[str] = []
        all_probs: list[float] = []
        baseline_probs: list[float] = []
        for batch in iter_prefetched_batches(
            split_rows,
            batch_size=len(split_rows),
            shuffle=False,
            seed=seed,
            prefetch_buffer=1,
        ):
            ids = [item[0] for item in batch]
            feats = [item[1] for item in batch]
            probs = model.predict_proba_batch(feats)
            b_probs = baseline.predict_batch(feats)
            if any(not math.isfinite(p) for p in probs + b_probs):
                raise SmokeTestError(f"Non-finite prediction encountered on split {split_name!r}")
            all_ids.extend(ids)
            all_probs.extend(probs)
            baseline_probs.extend(b_probs)

        eval_results[split_name] = {
            "record_ids": all_ids,
            "prediction_shape": [len(all_probs)],
            "model_probabilities": all_probs,
            "constant_baseline_probabilities": baseline_probs,
            "constant_baseline_is_naive": baseline.is_naive_baseline,
        }

    return {
        "is_synthetic_pipeline_verification": True,
        "disclaimer": FIXTURE_DISCLAIMER,
        "python_version": sys.version.split()[0],
        "seed": seed,
        "total_samples": total_samples,
        "epoch_count": epochs,
        "step_count": step_count,
        "step_losses": step_losses,
        "final_loss": step_losses[-1],
        "all_outputs_finite": True,
        "requires_gpu_or_credentials": False,
        "evaluations": eval_results,
    }
