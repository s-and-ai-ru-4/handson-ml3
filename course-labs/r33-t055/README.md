# R33-T055: Majority-class baseline

This component evaluates the simplest honest classification baseline on a synthetic fixture. It makes no claim about real-dataset accuracy.

The eight rows use stable IDs `r1`-`r8`, unique group IDs `g1`-`g8`, `x1 = 0..7`, `x2 = 1`, and labels `[0,0,0,0,1,1,1,1]`. The fixed stratified split is train `r1,r2,r3,r5,r6`, validation `r4,r7`, and test `r8`. This gives an unambiguous training majority of 0 and a held-out label of 1.

The baseline learns only the majority class from training data. It predicts 0 for the test row `r8`; held-out accuracy is `0.0`.

Run:

```bash
python3 -m unittest discover -s course-labs/r33-t055 -p "test_*.py"
```
