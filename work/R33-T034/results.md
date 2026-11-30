# Verification Record: R33-T034

> Fictional text fixture results verify evaluation metrics only, not real-world or clinical performance.

## Tool Versions

- Python: `3.9.6` (standard library only; no third-party packages required)
- OS: `macOS-27.2.1-arm64-arm-64bit`

## Expected vs Actual Summary

| Check | Expected | Actual |
| :--- | :--- | :--- |
| Canonical `truth=[1,1,0,0] / pred=[1,0,1,0]` | `precision=0.5, recall=0.5` | `precision=0.5, recall=0.5` |
| Independent cross-check agreement | `precision=0.5, recall=0.5` | `precision=0.5, recall=0.5` |
| Regression `truth=[1,2,3] / pred=[1,3,2]` MAE | `0.666667` | `0.666667` |
| Held-out test `macro` F1 (`t5, t6`) | `1.0` | `1.0` |

## Unit Test Run

Command: `python3 -m unittest discover -s course-labs/r33-t034 -p "test_*.py" -v`

```text
test_canonical_classification_and_regression_metric_examples (test_pipeline.TestNlpMetricVerification) ... ok
test_disjoint_splits_and_heldout_fixture_evaluation (test_pipeline.TestNlpMetricVerification) ... ok
test_fixture_contract_matches_literal_records (test_pipeline.TestNlpMetricVerification) ... ok
test_zero_denominator_and_averaging_behavior (test_pipeline.TestNlpMetricVerification) ... ok

----------------------------------------------------------------------
Ran 4 tests in 0.000s

OK
```
