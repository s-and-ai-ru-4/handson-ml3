# Verification Record: R33-T037

Note: Outputs below use the 10-day synthetic series (`course-labs/r33-t037/fixture.csv`) for configuration reproducibility verification only, not as real-world forecasting evidence.

## Tool Versions

- Python: `3.15.2` (venv, standard library only)
- OS: `macOS-27.2.1-arm64-arm-64bit-Mach-O`

## Expected vs Actual

| Check | Expected | Actual |
| :--- | :--- | :--- |
| Chronological splits (`train` / `val` / `test`) | `d1..d6` / `d7..d8` / `d9..d10` | `['d1', 'd2', 'd3', 'd4', 'd5', 'd6']` / `['d7', 'd8']` / `['d9', 'd10']` |
| Reloaded config matches pre-save splits & predictions | `True` | `True` |
| Validation predictions (`d7, d8`) | `[14.359941, 14.828035]` | `[14.359941, 14.828035]` |
| Test predictions (`d9, d10`) | `[15.259939, 15.201499]` | `[15.259939, 15.201499]` |

## Unit Test Run

Command: `python3 -m unittest discover -s course-labs/r33-t037 -p "test_*.py" -v`

```text
test_fixture_values_and_chronological_splits (test_pipeline.TestSequenceConfigReproducibility.test_fixture_values_and_chronological_splits) ... ok
test_rejects_incompatible_input_shapes (test_pipeline.TestSequenceConfigReproducibility.test_rejects_incompatible_input_shapes) ... ok
test_rejects_unknown_fields_and_contradictory_settings (test_pipeline.TestSequenceConfigReproducibility.test_rejects_unknown_fields_and_contradictory_settings) ... ok
test_save_and_reload_reconstructs_splits_and_predictions (test_pipeline.TestSequenceConfigReproducibility.test_save_and_reload_reconstructs_splits_and_predictions) ... ok

----------------------------------------------------------------------
Ran 4 tests in 0.016s

OK
```

## Deliberate Mismatch Check

Altering expected test predictions `[15.259939, 15.201499]` to `[99.0, 99.0]` in a temporary copy failed with exit code `1`:

```text
...F
======================================================================
FAIL: test_save_and_reload_reconstructs_splits_and_predictions (test_pipeline.TestSequenceConfigReproducibility.test_save_and_reload_reconstructs_splits_and_predictions)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/neg_r33_t037/test_pipeline.py", line 44, in test_save_and_reload_reconstructs_splits_and_predictions
    self.assertEqual(first_run["splits"]["test"]["predicted"], [99.0, 99.0])
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: Lists differ: [15.259939, 15.201499] != [99.0, 99.0]

First differing element 0:
15.259939
99.0

- [15.259939, 15.201499]
+ [99.0, 99.0]

----------------------------------------------------------------------
Ran 4 tests in 0.013s

FAILED (failures=1)
```
