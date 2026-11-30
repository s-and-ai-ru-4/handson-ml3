# R33-T046 Verification Results

> **Synthetic Fixture Notice:** Results below are from an 8-row synthetic classification fixture for pipeline verification only, not real dataset observations or clinical/real-world performance evidence. Remove `work/R33-T046/` from any later upstream PR.

- **Python Version:** `3.9.6` (standard library only)
- **Check Command:** `python3 -m unittest discover -s course-labs/r33-t046 -p "test_*.py" -v`
- **Test Status:** Passed (4 tests, OK)
- **Deliberate Mismatch Check:** Changing expected test predictions from `{"r3": 0, "r7": 1}` to `{"r3": 1, "r7": 0}` in a scratch copy exited with code `1`.
- **Tree Rule Learned on Train (`r1, r4, r5, r8`):** `x1 <= 3.5 -> 0`, `x1 > 3.5 -> 1`
- **Val Predictions (`r2, r6`):** `{'r2': 0, 'r6': 1}` (expected `{"r2": 0, "r6": 1}`)
- **Test Predictions (`r3, r7`):** `{'r3': 0, 'r7': 1}` (expected `{"r3": 0, "r7": 1}`)
