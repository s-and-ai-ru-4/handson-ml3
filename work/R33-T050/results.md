# R33-T050 Verification Results

> **Synthetic Fixture Notice:** Results below are from a 6-image synthetic 4x4 grayscale CPU smoke fixture for bounded pipeline interface smoke testing only, not real dataset observations or evidence of real-world/clinical performance. Remove `work/R33-T050/` from any later upstream PR.

- **Python Version:** `3.9.6` (standard library only)
- **Check Command:** `python3 -m unittest discover -s course-labs/r33-t050 -p "test_*.py" -v`
- **Test Status:** Passed (4 tests, OK)
- **Deliberate Mismatch Check:** Changing expected `step_count` from `2` to `99` in a scratch copy exited with code `1`.
- **Recorded Steps / Epochs:** `2` steps, `1` epoch, final finite loss `0.825939`
- **Val / Test Shapes:** `val=[2]`, `test=[2]`
