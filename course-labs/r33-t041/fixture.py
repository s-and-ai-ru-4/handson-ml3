"""Synthetic time-series fixture loader for R33-T041.

These ten consecutive daily records are simulated data created strictly
for data-contract verification, not CTA ridership observations or real-world
performance claims.
"""

import json
from pathlib import Path

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.json"


def load_fixture(path=FIXTURE_PATH):
    """Load the synthetic fixture payload and return its metadata and records."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


_PAYLOAD = load_fixture()
IS_SYNTHETIC = bool(_PAYLOAD["is_synthetic"])
SCHEMA = tuple(_PAYLOAD["schema"])
RECORDS = tuple(_PAYLOAD["records"])


if __name__ == "__main__":
    print("Synthetic fixture:", IS_SYNTHETIC)
    print("Schema:", SCHEMA)
    print("IDs:", [r["record_id"] for r in RECORDS])
    print("Values:", [r["value"] for r in RECORDS])
