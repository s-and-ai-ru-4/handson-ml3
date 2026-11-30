"""Classification and regression metric cross-checks."""

import json
from pathlib import Path


def binary_precision_recall(truth, prediction):
    if len(truth) != len(prediction):
        raise ValueError("truth and prediction lengths differ")
    tp = fp = fn = 0
    for actual, predicted in zip(truth, prediction):
        if actual not in (0, 1) or predicted not in (0, 1):
            raise ValueError("binary values must be 0 or 1")
        tp += actual == 1 and predicted == 1
        fp += actual == 0 and predicted == 1
        fn += actual == 1 and predicted == 0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {"precision": precision, "recall": recall}


def mean_absolute_error(truth, prediction):
    if len(truth) != len(prediction) or not truth:
        raise ValueError("truth and prediction must be non-empty and equal length")
    return sum(abs(a - b) for a, b in zip(truth, prediction)) / len(truth)


def load_fixture(path=None):
    fixture_path = Path(path or Path(__file__).with_name("fixture.json"))
    with fixture_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
