"""Majority-class baseline for a synthetic classification fixture."""

import json
from collections import Counter
from pathlib import Path


def fit_majority(train_records):
    if not train_records:
        raise ValueError("training records must not be empty")
    counts = Counter(record["label"] for record in train_records)
    max_count = max(counts.values())
    tied = sorted(label for label, count in counts.items() if count == max_count)
    if len(tied) != 1:
        raise ValueError("majority class is tied; no deterministic class selected")
    return tied[0]


def accuracy(truth, predictions):
    if not truth or len(truth) != len(predictions):
        raise ValueError("truth and predictions must be non-empty and equal length")
    return sum(a == b for a, b in zip(truth, predictions)) / len(truth)


def fixed_split_evaluation(records, fixture_splits):
    train_ids = set(fixture_splits["train"])
    test_ids = set(fixture_splits["test"])
    validation_ids = set(fixture_splits["validation"])
    if train_ids & test_ids or train_ids & validation_ids or test_ids & validation_ids:
        raise ValueError("fixed splits overlap")
    train = [record for record in records if record["record_id"] in train_ids]
    test = [record for record in records if record["record_id"] in test_ids]
    majority = fit_majority(train)
    predictions = [majority] * len(test)
    return {
        "majority_class": majority,
        "predictions": predictions,
        "accuracy": accuracy([record["label"] for record in test], predictions),
    }


def load_fixture(path=None):
    fixture_path = Path(path or Path(__file__).with_name("fixture.json"))
    with fixture_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
