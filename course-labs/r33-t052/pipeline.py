"""Deterministic split manifest and fixed-centroid assignment."""

import json
import math
import random
from pathlib import Path


def validate_fixture(records):
    if not isinstance(records, list) or not records:
        raise ValueError("fixture must contain a non-empty record list")
    seen = set()
    for record in records:
        record_id = record.get("record_id") if isinstance(record, dict) else None
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("every record needs a non-empty record_id")
        if record_id in seen:
            raise ValueError("duplicate record_id: " + record_id)
        seen.add(record_id)
        for field in ("x1", "x2"):
            value = record.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("malformed numeric field " + field + " for " + record_id)


def create_split_manifest(records, seed=42):
    validate_fixture(records)
    ids = sorted(record["record_id"] for record in records)
    shuffled = ids[:]
    random.Random(seed).shuffle(shuffled)
    manifest = {
        "train": shuffled[:3],
        "validation": shuffled[3:4],
        "test": shuffled[4:],
    }
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest):
    for name in ("train", "validation", "test"):
        if name not in manifest:
            raise ValueError("missing split: " + name)
    groups = [set(manifest[name]) for name in ("train", "validation", "test")]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError("overlapping record IDs across splits")
    return manifest


def fixed_centroid_assignments(records, centroids=((0, 0), (5, 5))):
    validate_fixture(records)
    assignments = {}
    for record in records:
        point = (record["x1"], record["x2"])
        distances = [math.hypot(point[0] - cx, point[1] - cy) for cx, cy in centroids]
        assignments[record["record_id"]] = distances.index(min(distances))
    return assignments


def load_fixture(path=None):
    fixture_path = Path(path or Path(__file__).with_name("fixture.json"))
    with fixture_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
