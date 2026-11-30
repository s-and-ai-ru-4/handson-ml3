# R33-T048 Verification Results

> **Synthetic Fixture Notice:** Results below are from a 6-row deterministic formula fixture (`target = 2*x1 + 1`) for error-analysis pipeline verification only, not real-world housing observations or performance evidence. Remove `work/R33-T048/` from any later upstream PR.

- **Python Version:** `3.9.6` (standard library only)
- **Check Command:** `python3 -m unittest discover -s course-labs/r33-t048 -p "test_*.py" -v`
- **Test Status:** Passed (4 tests, OK)
- **Deliberate Mismatch Check:** Changing expected error `record_id` from `"r6"` to `"r99"` in a scratch copy exited with code `1`.
- **Error Rows:** `[{'record_id': 'r6', 'split': 'test', 'expected': 11.0, 'predicted': 5.0, 'residual': -6.0, 'abs_error': 6.0, 'reason_category': 'deliberate_wrong_prediction'}]`
- **Summary:** `{'total_evaluated': 2, 'correct_count': 1, 'error_count': 1, 'counts_by_reason': {'deliberate_wrong_prediction': 1}, 'mae': 3.0, 'rmse': 4.242640687119285, 'max_abs_error': 6.0}`
