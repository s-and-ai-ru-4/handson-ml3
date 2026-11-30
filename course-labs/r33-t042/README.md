# R33-T042: Prevent Split Leakage

> Accompanies [`08_dimensionality_reduction.ipynb`](../../08_dimensionality_reduction.ipynb) (**Principal Components**).

## 1. Objective

Implement a deterministic train/validation/test split manifest for a small synthetic dataset.

The objective is to prevent record, group and user leakage, preserve chronological ordering for time-series data, and verify nearest-centroid assignments.

## 2. Dataset

This project uses six simulated records.

| record_id | x1 | x2 |
|---|---:|---:|
| P1 | 0 | 0 |
| P2 | 0 | 1 |
| P3 | 1 | 0 |
| P4 | 5 | 5 |
| P5 | 5 | 6 |
| P6 | 6 | 5 |

Schema:
- record_id: string
- x1: numeric
- x2: numeric

The dataset is synthetic and is used only for pipeline verification.

## 3. Implementation

- `fixture.py`: Synthetic dataset, centroids and nearest-centroid calculation.
- `pipeline.py`: Deterministic split manifest and leakage validation.
- `test_pipeline.py`: Automated unit tests.

Default split configuration:
- Random seed: 42
- Training ratio: 0.50
- Validation ratio: 0.25
- Test ratio: 0.25

## 4. Nearest-Centroid Assignments

Centroids:
- Centroid 0: (0, 0)
- Centroid 1: (5, 5)

Expected assignments:

`[0, 0, 0, 1, 1, 1]`

The implementation assigns each record to its nearest centroid using squared Euclidean distance.

## 5. Data Leakage Prevention

The implementation checks:

- Duplicate record IDs.
- Missing or unexpected records in the manifest.
- Overlapping records across splits.
- Group leakage.
- User leakage.
- Missing or inconsistent timestamps.
- Chronological ordering of time-series splits.
- Overlapping or touching time ranges between separate groups.

Records connected through a shared group or user are kept together.

## 6. Testing

Run the unit tests from the repository root:

```bash
python3 -m unittest discover -s course-labs/r33-t042 -p "test_*.py" -v
```

Latest verified result: 22 tests passed (offline, CPU-only, bounded).

Runtime & prerequisites:
- Python `3.14.5` using the Python standard library only (`json`, `math`, `random`, `numbers`, `pathlib`, `tempfile`, `unittest`).
- No NumPy, scikit-learn, GPU, network access, or external datasets are required.

## 7. Evidence and Reproducibility

Evidence files are stored in `work/R33-T042/`:

- `inputs.json`: Input records, schema, centroids and split configuration.
- `expected_results.json`: Expected split manifest and centroid assignments.
- `actual_results.json`: Actual results and comparison status.
- `tool_versions.txt`: Python, platform and Git versions.
- `test_runs.log`: Output of the passing unittest run and deliberate mismatch failure verification.

The fixed random seed (`seed=42`) makes non-time-series splitting reproducible.
Deterministic manifest output for the 6-point fixture:
- `train`: `["P4", "P2", "P3"]`
- `validation`: `["P5", "P1"]`
- `test`: `["P6"]`

## 8. Limitations

The six-point dataset is simulated. Its results demonstrate pipeline verification only and are not evidence of real-world or clinical performance.

No real-world dataset or performance claim is included. Any optional real-data extension must separately record its source, licence, access requirements, and split design.