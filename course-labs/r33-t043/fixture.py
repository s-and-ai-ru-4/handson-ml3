"""Synthetic 4x4 grayscale image fixture loader for R33-T043.

These six simulated 4x4 images are strictly for CPU pipeline verification,
not Fashion MNIST observations or evidence of real-world performance.
"""

import json
from pathlib import Path

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.json"


def load_fixture(path=FIXTURE_PATH):
    """Load the synthetic fixture payload."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


_PAYLOAD = load_fixture()
IS_SYNTHETIC = bool(_PAYLOAD["is_synthetic"])
SCHEMA = tuple(_PAYLOAD["schema"])
SPLIT_GROUPS = _PAYLOAD["split_groups"]
RECORDS = tuple(_PAYLOAD["records"])


if __name__ == "__main__":
    print("Synthetic fixture:", IS_SYNTHETIC)
    print("Schema:", SCHEMA)
    print("Records:", [(r["record_id"], r["group_id"], r["label"]) for r in RECORDS])
