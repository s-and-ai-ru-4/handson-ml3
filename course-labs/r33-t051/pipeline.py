"""Schema validation for the R33-T051 synthetic text fixture."""

import json
from pathlib import Path


class ValidationError(ValueError):
    pass


def validate_record(record):
    record_id = record.get("record_id") if isinstance(record, dict) else None
    display_id = record_id if isinstance(record_id, str) and record_id else "<missing>"
    failures = []
    if not isinstance(record_id, str) or not record_id.strip():
        failures.append({"record_id": display_id, "field": "record_id", "reason": "missing or invalid record_id"})
    text = record.get("text") if isinstance(record, dict) else None
    if not isinstance(text, str) or not text.strip():
        failures.append({"record_id": display_id, "field": "text", "reason": "missing or malformed text"})
    label = record.get("label") if isinstance(record, dict) else None
    if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
        failures.append({"record_id": display_id, "field": "label", "reason": "label must be integer 0 or 1"})
    return failures


def validate_records(records):
    if not isinstance(records, list):
        raise ValidationError("records must be a list")
    failures = []
    seen = set()
    for record in records:
        failures.extend(validate_record(record))
        if isinstance(record, dict):
            record_id = record.get("record_id")
            if isinstance(record_id, str) and record_id:
                if record_id in seen:
                    failures.append({"record_id": record_id, "field": "record_id", "reason": "duplicate record_id"})
                seen.add(record_id)
    return failures


def load_fixture(path=None):
    fixture_path = Path(path or Path(__file__).with_name("fixture.json"))
    with fixture_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
