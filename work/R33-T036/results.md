# Verification Record: R33-T036

Note: Results below come from the 8-row synthetic smoke fixture (`course-labs/r33-t036/fixture.csv`) and verify pipeline interfaces only, not real-world or clinical performance.

## Tool Versions

- Python: `3.15.2` (venv, standard library only; no third-party packages used)
- OS: `macOS-27.2.1-arm64-arm-64bit-Mach-O`

## Expected vs Actual Summary

| Check | Expected | Actual |
| :--- | :--- | :--- |
| Test record IDs (`g4`) | `['r3', 'r7']` | `['r3', 'r7']` |
| Test predictions (`0` deg) | `[0, 1]` | `[0, 1]` |
| Prediction / probability shapes | `[2]` / `[2, 2]` | `[2]` / `[2, 2]` |
| Test log-loss (`0` deg) | `0.182322` | `0.182322` |
| Candidate steps (`0` deg vs `45` deg) | `3` vs `6` (`<= 20`) | `3` vs `6` |
| Constant baseline `is_naive_baseline` | `True` | `True` |

## Unit Test Run

Command: `python3 -m unittest discover -s course-labs/r33-t036 -p "test_*.py" -v`

```text
test_fixture_matches_contract (test_pipeline.TestAxisOrientationSmokeRun.test_fixture_matches_contract) ... ok
test_naive_baseline_is_explicitly_labelled (test_pipeline.TestAxisOrientationSmokeRun.test_naive_baseline_is_explicitly_labelled) ... ok
test_rejects_invalid_inputs_and_budget_violations (test_pipeline.TestAxisOrientationSmokeRun.test_rejects_invalid_inputs_and_budget_violations) ... ok
test_smoke_run_outputs_and_rotation_step_count (test_pipeline.TestAxisOrientationSmokeRun.test_smoke_run_outputs_and_rotation_step_count) ... ok
test_stratified_group_disjoint_split (test_pipeline.TestAxisOrientationSmokeRun.test_stratified_group_disjoint_split) ... ok

----------------------------------------------------------------------
Ran 5 tests in 0.001s

OK
```

## Deliberate Mismatch Failure Check

Temporarily changing expected test predictions `[0, 1]` to `[1, 1]` in an isolated scratch copy exited with code `1`:

```text
...F.
======================================================================
FAIL: test_smoke_run_outputs_and_rotation_step_count (test_pipeline.TestAxisOrientationSmokeRun.test_smoke_run_outputs_and_rotation_step_count)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/neg_r33_t036/test_pipeline.py", line 59, in test_smoke_run_outputs_and_rotation_step_count
    self.assertEqual(test_out["predictions"], [1, 1])
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Lists differ: [0, 1] != [1, 1]

First differing element 0:
0
1

- [0, 1]
?  ^

+ [1, 1]
?  ^


----------------------------------------------------------------------
Ran 5 tests in 0.001s

FAILED (failures=1)
```
