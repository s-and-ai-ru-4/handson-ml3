# Verification Record: R33-T038

Note: Results use the 8-row synthetic classification fixture (`course-labs/r33-t038/fixture.csv`) for error-reporting verification only, not real-world performance evaluation.

## Tool Versions

- Python: `3.15.2` (venv, standard library only)
- OS: `macOS-27.2.1-arm64-arm-64bit-Mach-O`

## Expected vs Actual

| Check | Expected | Actual |
| :--- | :--- | :--- |
| Clean test error count (`s3, s7`) | `0` | `0` |
| Injected wrong row (`s3`) | `expected=0, predicted=1, reason=injected_prediction_override` | `{'record_id': 's3', 'expected_value': 0, 'predicted_value': 1, 'reason_category': 'injected_prediction_override'}` |
| Correct test row `s7` omitted from `error_rows` | `True` | `True` |
| Aggregate `error_count` == `len(error_rows)` | `1 == 1` | `1 == 1` |

## Unit Test Run

Command: `python3 -m unittest discover -s course-labs/r33-t038 -p "test_*.py" -v`

```text
test_fixture_and_stratified_splits (test_pipeline.TestAdaBoostErrorReport.test_fixture_and_stratified_splits) ... ok
test_injected_error_present_and_correct_prediction_excluded (test_pipeline.TestAdaBoostErrorReport.test_injected_error_present_and_correct_prediction_excluded) ... ok
test_model_error_reason_categories (test_pipeline.TestAdaBoostErrorReport.test_model_error_reason_categories) ... ok
test_rejects_invalid_report_arguments (test_pipeline.TestAdaBoostErrorReport.test_rejects_invalid_report_arguments) ... ok

----------------------------------------------------------------------
Ran 4 tests in 0.001s

OK
```

## Deliberate Mismatch Check

Changing expected `predicted_value` from `1` to `0` in a scratch copy failed with exit code `1`:

```text
.F..
======================================================================
FAIL: test_injected_error_present_and_correct_prediction_excluded (test_pipeline.TestAdaBoostErrorReport.test_injected_error_present_and_correct_prediction_excluded)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/neg_r33_t038/test_pipeline.py", line 37, in test_injected_error_present_and_correct_prediction_excluded
    self.assertEqual(
    ~~~~~~~~~~~~~~~~^
        injected["error_rows"][0],
        ^^^^^^^^^^^^^^^^^^^^^^^^^^
    ...<5 lines>...
        },
        ^^
    )
    ^
AssertionError: {'rec[45 chars]d_value': 1, 'reason_category': 'injected_prediction_override'} != {'rec[45 chars]d_value': 0, 'reason_category': 'injected_prediction_override'}
  {'expected_value': 0,
-  'predicted_value': 1,
?                     ^

+  'predicted_value': 0,
?                     ^

   'reason_category': 'injected_prediction_override',
   'record_id': 's3'}

----------------------------------------------------------------------
Ran 4 tests in 0.001s

FAILED (failures=1)
```
