# R33-T032: Chapter 6 Leakage-Free Split Manifest

This scoped teaching component accompanies the **Making Predictions** section of [`06_decision_trees.ipynb`](../../06_decision_trees.ipynb). It implements a deterministic, group-disjoint stratified split manifest and chronological split validator on an 8-row CPU smoke fixture.

> **Scope & Synthetic Data Notice:** `fixture.csv` contains 8 synthetic rows (`x1=0..7`, `x2=1`, `label=[0,0,0,0,1,1,1,1]`) created strictly for split-hygiene and prediction-interface verification. These are **not** observations from the Iris dataset or any real/clinical cohort, and test outputs are pipeline verification only.

## Fixture Contract (`fixture.csv`)

Schema: `(record_id, group_id, x1, x2, label)`

| `record_id` | `group_id` | `x1` | `x2` | `label` | Assigned Split |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `r1` | `g1` | 0 | 1 | 0 | `train` |
| `r2` | `g3` | 1 | 1 | 0 | `val` |
| `r3` | `g4` | 2 | 1 | 0 | `test` |
| `r4` | `g2` | 3 | 1 | 0 | `train` |
| `r5` | `g2` | 4 | 1 | 1 | `train` |
| `r6` | `g3` | 5 | 1 | 1 | `val` |
| `r7` | `g4` | 6 | 1 | 1 | `test` |
| `r8` | `g1` | 7 | 1 | 1 | `train` |

- `train` (`g1, g2`): `['r1', 'r4', 'r5', 'r8']` (2 label `0`, 2 label `1`)
- `val` (`g3`): `['r2', 'r6']` (1 label `0`, 1 label `1`)
- `test` (`g4`): `['r3', 'r7']` (1 label `0`, 1 label `1`)
- Chronological helper (`make_chronological_manifest`) enforces `max(train) <= min(val)` and `max(val) <= min(test)` for timestamped sequences.

## Environment & Prerequisites

- **Python:** `3.9.6` (standard library only; no NumPy, scikit-learn, or external service required).
- **Seed / Bounds:** `SEED = 42`, `MAX_ROWS = 32`, CPU-only, offline.

## Running the Check

```bash
python3 -m unittest discover -s course-labs/r33-t032 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- This manifest validates split disjointness and chronological ordering on a tiny synthetic fixture.
- Any extension to a real dataset must separately record its source, licence, access requirements, and group/time split design.
