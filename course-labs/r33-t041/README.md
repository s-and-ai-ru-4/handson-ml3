# R33-T041: Time-Series Data Contract Validator

> Accompanies [`15_processing_sequences_using_rnns_and_cnns.ipynb`](../../15_processing_sequences_using_rnns_and_cnns.ipynb) (**Basic RNNs**).

## 1. Objective

Implement a schema validator for sequential time-series inputs covering `record_id`, `timestamp`, and `value`. Every violation is reported with the offending `record_id`, `field`, and explicit `reason` without silently dropping records, and valid observations are partitioned chronologically into non-shuffled train, validation, and test splits.

## 2. Synthetic Dataset & Data Contract (`fixture.json`)

This component uses ten simulated consecutive daily observations (`d1` through `d10`):

| record_id | timestamp | value | split (no shuffling) |
|---|---|---:|---|
| d1 | 2026-01-01 | 10 | train |
| d2 | 2026-01-02 | 12 | train |
| d3 | 2026-01-03 | 11 | train |
| d4 | 2026-01-04 | 13 | train |
| d5 | 2026-01-05 | 15 | train |
| d6 | 2026-01-06 | 14 | train |
| d7 | 2026-01-07 | 16 | validation |
| d8 | 2026-01-08 | 18 | validation |
| d9 | 2026-01-09 | 17 | test |
| d10 | 2026-01-10 | 19 | test |

Contract rules enforced by `pipeline.py`:
- `record_id`: required non-empty, unique string; missing or duplicate IDs fail with index/ID diagnostics.
- `timestamp`: required valid ISO-8601 date/datetime string in strictly increasing chronological order.
- `value`: required finite scalar real number (`int` or `float`, excluding `bool`, `str`, `NaN`/`Inf`, and nested lists/tensors).
- Splits: first 6 records -> `train`, next 2 -> `validation`, final 2 -> `test`; `shuffle=True` is explicitly rejected.
- No silent dropping: `total_records == valid_count + failed_count`, and every field failure across all rows is returned in `ValidationReport.failures`.

> **Synthetic Data Notice:** `fixture.json` contains simulated daily observations created solely for data-contract verification. It is **not** the Chicago Transit Authority ridership dataset used in Chapter 15 and does not constitute evidence of real-world or clinical performance.

## 3. Files

- `fixture.json`: Literal 10-day synthetic fixture and contract metadata.
- `fixture.py`: Loader exposing `IS_SYNTHETIC`, `SCHEMA`, and `RECORDS`.
- `pipeline.py`: Schema validator (`validate_time_series_records`), chronological splitter (`split_time_series`), and summary helper (`summarize_splits`).
- `test_pipeline.py`: Offline CPU-only unit tests.

## 4. Verification & Prerequisites

Run the automated check from the repository root:

```bash
python3 -m unittest discover -s course-labs/r33-t041 -p "test_*.py" -v
```

Runtime & prerequisites:
- Python `3.14.5` using the Python standard library only (`dataclasses`, `datetime`, `json`, `math`, `numbers`, `pathlib`, `random`, `re`, `typing`, `unittest`).
- No NumPy, TensorFlow, GPU, network access, or external dataset is required.

Verification outputs (`inputs.json`, `expected_results.json`, `actual_results.json`, `tool_versions.txt`, `test_runs.log`) are recorded under `work/R33-T041/` for the organisation-fork submission (excluded from any later upstream PR).

## 5. Limits & Real-Data Extension Policy

These synthetic fixture results verify schema validation and chronological split enforcement only. Any optional real-data extension (such as Chicago Transit Authority ridership data) must separately document its source, licence, access requirements, and leak-free chronological split design before making empirical claims.
