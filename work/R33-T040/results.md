# Verification Record: R33-T040

Note: Outputs below use the 6-image synthetic `4x4` grayscale fixture (`course-labs/r33-t040/fixture.json`) for saved-pipeline verification only, not real-world computer vision evaluation.

## Tool Versions

- Python: `3.15.2` (venv, standard library only)
- OS: `macOS-27.2.1-arm64-arm-64bit-Mach-O`

## Expected vs Actual

| Check | Expected | Actual |
| :--- | :--- | :--- |
| Before/after JSON reload agreement (`tol=1e-9`) | `True` | `True` |
| `img_3` (all-zero `4x4`) label & prob | `[0, 0.017986]` | `[0, 0.017986]` |
| `img_6` (diagonal `255` `4x4`) label & prob | `[1, 0.982014]` | `[1, 0.982014]` |
| `img_6` localization `bbox` | `[0.0, 0.0, 0.982014, 0.982014]` | `[0.0, 0.0, 0.982014, 0.982014]` |

## Unit Test Run

Command: `python3 -m unittest discover -s course-labs/r33-t040 -p "test_*.py" -v`

```text
test_fixture_six_4x4_images_and_splits (test_pipeline.TestSavedImagePipelineInterface.test_fixture_six_4x4_images_and_splits) ... ok
test_rejects_malformed_inference_images (test_pipeline.TestSavedImagePipelineInterface.test_rejects_malformed_inference_images) ... ok
test_rejects_version_schema_mismatches_and_pickles (test_pipeline.TestSavedImagePipelineInterface.test_rejects_version_schema_mismatches_and_pickles) ... ok
test_save_reload_equivalence_without_training_data (test_pipeline.TestSavedImagePipelineInterface.test_save_reload_equivalence_without_training_data) ... ok

----------------------------------------------------------------------
Ran 4 tests in 0.001s

OK
```

## Deliberate Mismatch Check

Altering expected `img_6` probability `0.982014` to `0.500000` in a temporary copy failed with exit code `1`:

```text
...F
======================================================================
FAIL: test_save_reload_equivalence_without_training_data (test_pipeline.TestSavedImagePipelineInterface.test_save_reload_equivalence_without_training_data)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/neg_r33_t040/test_pipeline.py", line 60, in test_save_reload_equivalence_without_training_data
    self.assertAlmostEqual(preds_after[1]["class_prob"], 0.500000, places=6)
    ~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0.982014 != 0.5 within 6 places (0.48201400000000005 difference)

----------------------------------------------------------------------
Ran 4 tests in 0.002s

FAILED (failures=1)
```
