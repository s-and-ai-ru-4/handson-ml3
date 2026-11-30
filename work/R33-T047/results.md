# R33-T047 Verification Results

> **Synthetic Fixture Notice:** Results below are from a 6-image synthetic 4x4 grayscale CPU smoke fixture for saved-model interface verification only, not Fashion-MNIST or real-world/clinical performance evidence. Remove `work/R33-T047/` from any later upstream PR.

- **Python Version:** `3.9.6` (standard library only)
- **Check Command:** `python3 -m unittest discover -s course-labs/r33-t047 -p "test_*.py" -v`
- **Test Status:** Passed (4 tests, OK)
- **Deliberate Mismatch Check:** Changing expected test labels from `[0, 1]` to `[1, 0]` in a scratch copy exited with code `1`.
- **Val Predictions:** `[{'record_id': 'img_02', 'probability': 0.25378793657816884, 'predicted_label': 0}, {'record_id': 'img_05', 'probability': 0.834303237599762, 'predicted_label': 1}]`
- **Test Predictions:** `[{'record_id': 'img_03', 'probability': 0.25378793657816884, 'predicted_label': 0}, {'record_id': 'img_06', 'probability': 0.834303237599762, 'predicted_label': 1}]`
