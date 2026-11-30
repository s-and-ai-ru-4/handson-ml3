# R33-T049 Verification Results

> **Synthetic Fixture Notice:** Results below are from a 6-image synthetic 4x4 grayscale CPU smoke fixture for bounded perturbation and type-conversion checks only, not real dataset observations or evidence of broad adversarial robustness or real-world/clinical performance. Remove `work/R33-T049/` from any later upstream PR.

- **Python Version:** `3.9.6` (standard library only)
- **Check Command:** `python3 -m unittest discover -s course-labs/r33-t049 -p "test_*.py" -v`
- **Test Status:** Passed (4 tests, OK)
- **Deliberate Mismatch Check:** Changing expected aligned label for `img_06` from `1` to `0` in a scratch copy exited with code `1`.
- **Permuted Input Order:** `['img_03', 'img_05', 'img_06', 'img_02']`
- **Aligned Predictions (Baseline / Permuted / Casted):** `{'img_03': 0, 'img_05': 1, 'img_06': 1, 'img_02': 0}`
