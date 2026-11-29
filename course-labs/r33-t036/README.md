# R33-T036: Chapter 6 Axis-Orientation Smoke Run

This directory adds a small CPU-only classification smoke test beside the "Sensitivity to axis orientation" section of [`06_decision_trees.ipynb`](../../06_decision_trees.ipynb). It checks data validation, split hygiene, candidate split step counting, and finite output shapes using only the Python 3 standard library.

> **Scope note:** `fixture.csv` is an 8-row synthetic table created strictly for pipeline verification. It does not come from Iris or moons data, and results on this fixture are interface checks rather than evidence of real-world or clinical model accuracy.

## Fixture Contract (`fixture.csv`)

Schema: `(record_id, group_id, x1, x2, label)`

| record_id | group_id | x1 | x2 | label | Split |
| :--- | :--- | ---: | ---: | ---: | :--- |
| r1 | g1 | 0 | 1 | 0 | train |
| r2 | g3 | 1 | 1 | 0 | val |
| r3 | g4 | 2 | 1 | 0 | test |
| r4 | g2 | 3 | 1 | 0 | train |
| r5 | g2 | 4 | 1 | 1 | train |
| r6 | g3 | 5 | 1 | 1 | val |
| r7 | g4 | 6 | 1 | 1 | test |
| r8 | g1 | 7 | 1 | 1 | train |

Each group pairs one class-0 record with one class-1 record so `train` (`g1, g2`), `val` (`g3`), and `test` (`g4`) remain group-disjoint while keeping a 50/50 class ratio in every split.

## Pipeline Behavior and Limits

- **Model (`pipeline.py`):** Single-pass depth-1 axis-aligned decision stump (`axis_decision_stump`, `seed=42`, `epochs=1`) capped at `MAX_SAMPLES = 32` and `MAX_STEPS = 20` threshold evaluations. A constant majority baseline (`constant_majority_baseline`, `is_naive_baseline=True`) is also included for comparison.
- **Axis orientation check:** At `0` degrees, `x2 = 1` is constant across all rows, so only 3 midpoint thresholds along `x1` are evaluated (`step_count = 3`, selecting threshold `3.5`). Rotating inputs by `45` degrees makes both rotated coordinates vary and increases the candidate threshold checks to `step_count = 6`.
- **Expected test output (`0` deg):** `r3 -> 0`, `r7 -> 1`, prediction shape `[2]`, probability shape `[2, 2]`, Laplace-smoothed binary log-loss `0.182322`.
- **Limits and real-data extensions:** An axis-aligned stump cannot represent oblique boundaries without rotation or deeper splits, and 8 synthetic points cannot measure generalization. Any optional extension using a real dataset must separately document its data source, license, access requirements, and leak-free split design.

## Prerequisites & Running Checks

- Python 3.10+ (standard library only: `csv`, `math`, `random`, `unittest`, `pathlib`; no third-party packages, GPU, or network access needed).

Run from the repository root:

```bash
python3 -m unittest discover -s course-labs/r33-t036 -p "test_*.py"
```
