# R33-T051: Text input schema verification

This bounded course component verifies a data contract for the Generating Shakespearean Text section. It is pipeline verification, not evidence of real-world or clinical performance.

The fixture is synthetic: six records (`t1`-`t6`) with texts and labels exactly as specified in `fixture.json`. The schema requires a non-empty string `record_id`, a non-empty string `text`, and an integer `label` equal to 0 or 1. Validation reports each failure by record ID, field, and reason and does not drop records. Duplicate IDs are rejected.

Run:

```bash
python3 -m unittest discover -s course-labs/r33-t051 -p "test_*.py"
```

No real dataset is used. Standard-library only. Optional real-data extensions require their source, licence, access requirements, and explicit split design to be documented separately.
