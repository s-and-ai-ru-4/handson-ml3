# Verification Record: R33-T035

> Synthetic 6-point fixture results verify training-only preprocessing and centroid assignment contracts only, not real-world or clinical performance.

## Tool Versions

- Python: `3.9.6` (standard library only; no third-party packages required)
- OS: `macOS-27.2.1-arm64-arm-64bit`

## Expected vs Actual Summary

| Check | Expected | Actual |
| :--- | :--- | :--- |
| Fixed centroids `(0,0), (5,5)` assignments | `[0, 0, 0, 1, 1, 1]` | `[0, 0, 0, 1, 1, 1]` |
| Training-only scaler `mean_` | `[2.5, 3.0]` | `[2.5, 3.0]` |
| Scaled output `dtype` / `shape` (all 6 points) | `float64` / `[6, 2]` | `float64` / `[6, 2]` |

## Unit Test Run

Command: `python3 -m unittest discover -s course-labs/r33-t035 -p "test_*.py" -v`

```text
test_deliberate_contamination_fixture_is_rejected (test_pipeline.TestPreprocessingContract) ... ok
test_fitting_on_heldout_impossible_through_public_transform_interface (test_pipeline.TestPreprocessingContract) ... ok
test_literal_fixture_and_fixed_centroid_assignments (test_pipeline.TestPreprocessingContract) ... ok
test_output_values_dtype_and_shape_asserted (test_pipeline.TestPreprocessingContract) ... ok

----------------------------------------------------------------------
Ran 4 tests in 0.001s

OK
```
