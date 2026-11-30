# R33-T052: Leakage-free split manifest

This component uses only the specified six-point synthetic fixture. It is pipeline verification, not evidence of real-world or clinical performance.

For seed 42, `create_split_manifest` deterministically assigns 3 records to train, 1 to validation, and 2 to test. Every run produces the exact same manifest. Record IDs are unique, and the manifest rejects overlap. The fixture has no group or time field; an optional real-data implementation must isolate groups and order time-series records chronologically.

The fixed centroids `(0,0)` and `(5,5)` produce assignments `[0,0,0,1,1,1]`.

Run:

```bash
python3 -m unittest discover -s course-labs/r33-t052 -p "test_*.py"
```

Standard-library only. Optional real-data extensions must document source, licence, access requirements, and split design.
