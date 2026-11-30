# Verification Record: R33-T031

> Synthetic fixture results are for pipeline schema contract verification only, not evidence of real-world or clinical performance.

## Tool Versions

- Python: `3.9.6` (standard library only; no third-party packages required)
- OS: `macOS-27.2.1-arm64-arm-64bit`

## Expected vs Actual Summary

| Check | Expected | Actual |
| :--- | :--- | :--- |
| Valid fixture records | `6` | `6` |
| Passed / Failed counts | `6` / `0` | `6` / `0` |
| Train / Val / Test record IDs | `['img_01', 'img_04']` / `['img_02', 'img_05']` / `['img_03', 'img_06']` | `['img_01', 'img_04']` / `['img_02', 'img_05']` / `['img_03', 'img_06']` |

## Unit Test Run

Command: `python3 -m unittest discover -s course-labs/r33-t031 -p "test_*.py" -v`

```text
test_duplicate_record_id_fails_with_specific_reason (test_pipeline.TestTfDataSchemaContract) ... ok
test_explicit_group_disjoint_train_val_test_splits_and_seeded_batching (test_pipeline.TestTfDataSchemaContract) ... ok
test_malformed_numeric_text_and_tensor_data_reported_without_dropping (test_pipeline.TestTfDataSchemaContract) ... ok
test_missing_id_fails_with_specific_reason_without_dropping_records (test_pipeline.TestTfDataSchemaContract) ... ok
test_valid_fixture_passes_and_matches_literal_contract (test_pipeline.TestTfDataSchemaContract) ... ok

----------------------------------------------------------------------
Ran 5 tests in 0.001s

OK
```
