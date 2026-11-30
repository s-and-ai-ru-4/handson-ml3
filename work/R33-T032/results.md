# Verification Record: R33-T032

> Synthetic fixture results verify split-hygiene and prediction contracts only, not real-world or clinical performance.

## Tool Versions

- Python: `3.9.6` (standard library only; no third-party packages required)
- OS: `macOS-27.2.1-arm64-arm-64bit`

## Expected vs Actual Summary

| Check | Expected | Actual |
| :--- | :--- | :--- |
| Train record IDs (`g1, g2`) | `['r1', 'r4', 'r5', 'r8']` | `['r1', 'r4', 'r5', 'r8']` |
| Val record IDs (`g3`) | `['r2', 'r6']` | `['r2', 'r6']` |
| Test record IDs (`g4`) | `['r3', 'r7']` | `['r3', 'r7']` |
| Test predicted labels | `[0, 1]` | `[0, 1]` |

## Unit Test Run

Command: `python3 -m unittest discover -s course-labs/r33-t032 -p "test_*.py" -v`

```text
test_chronological_time_series_split_and_future_leakage_rejection (test_pipeline.TestLeakageFreeSplitManifest) ... ok
test_fixture_contract_matches_literal_values (test_pipeline.TestLeakageFreeSplitManifest) ... ok
test_making_predictions_on_disjoint_splits (test_pipeline.TestLeakageFreeSplitManifest) ... ok
test_manifest_is_deterministic_disjoint_and_stratified (test_pipeline.TestLeakageFreeSplitManifest) ... ok
test_overlapping_record_ids_and_groups_are_rejected (test_pipeline.TestLeakageFreeSplitManifest) ... ok

----------------------------------------------------------------------
Ran 5 tests in 0.001s

OK
```
