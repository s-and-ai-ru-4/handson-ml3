"""One-step deterministic CPU smoke run."""

import json
import math
from pathlib import Path


def run_smoke(records, seed=42, max_steps=20):
    del seed
    if len(records) > 32:
        raise ValueError("smoke fixture exceeds 32 samples")
    if max_steps < 1 or max_steps > 20:
        raise ValueError("step count must be from 1 through 20")
    values = []
    labels = []
    for record in records:
        pixels = record["pixels"]
        if len(pixels) != 4 or any(len(row) != 4 for row in pixels):
            raise ValueError("pixels must be a 4x4 matrix")
        values.append(sum(sum(row) for row in pixels) / 16)
        labels.append(record["label"])
    constant = sum(labels) / len(labels)
    loss = sum((actual - constant) ** 2 for actual in labels) / len(labels)
    predictions = [constant] * len(records)
    if not math.isfinite(loss) or any(not math.isfinite(value) for value in predictions):
        raise ValueError("smoke run produced a non-finite result")
    return {
        "model": "constant-naive",
        "step_count": 1,
        "loss": loss,
        "prediction_count": len(predictions),
        "predictions": predictions,
        "pixel_sum_mean": sum(values) / len(values),
    }


def load_fixture(path=None):
    fixture_path = Path(path or Path(__file__).with_name("fixture.json"))
    with fixture_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
