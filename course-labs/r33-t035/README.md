# R33-T035: Chapter 9 Training-Only Preprocessing & Centroid Contract

This scoped teaching component accompanies the **Multiple Initializations** section of [`09_unsupervised_learning.ipynb`](../../09_unsupervised_learning.ipynb). It enforces training-only parameter fitting (`TrainOnlyStandardScaler`), read-only held-out `transform()`, contamination rejection, and deterministic fixed-centroid assignment verification.

> **Scope & Synthetic Data Notice:** `fixture.csv` contains six synthetic 2D points created strictly for preprocessing contract verification. It is **not** a real clustering dataset, and passing checks verify pipeline hygiene only—never real-world or clinical performance.

## Data Contract (`fixture.csv`)

Schema: `(record_id, x1, x2)`

| `record_id` | `x1` | `x2` | Split | Fixed Centroid `(0,0)` / `(5,5)` Assignment |
| :--- | ---: | ---: | :--- | ---: |
| `p1` | 0 | 0 | `train` | `0` |
| `p2` | 0 | 1 | `train` | `0` |
| `p3` | 1 | 0 | `val` | `0` |
| `p4` | 5 | 5 | `train` | `1` |
| `p5` | 5 | 6 | `train` | `1` |
| `p6` | 6 | 5 | `test` | `1` |

## Leakage & Preprocessing Guarantees

- `TrainOnlyStandardScaler.fit()` computes `mean_ = (2.5, 3.0)` and `std_ = (2.5, 2.5495097567963922)` exclusively on `train` (`p1, p2, p4, p5`).
- `TrainOnlyStandardScaler.transform(rows)` exposes no fitting flags and leaves `mean_` and `std_` immutable across held-out calls, returning explicit `dtype="float64"` and `shape=(N, 2)`.
- Deliberate contamination fixtures (overlapping IDs or non-training records passed to `fit()`) raise `ValueError`.

## Environment & Prerequisites

- **Python:** `3.9.6` (standard library only; no NumPy, scikit-learn, or external service required).
- **Seed / Bounds:** `SEED = 42`, `MAX_ROWS = 32`, CPU-only, offline.

## Running the Check

```bash
python3 -m unittest discover -s course-labs/r33-t035 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- This lab checks parameter retention, shape/dtype contracts, and contamination rejection on a 6-point fixture.
- Any extension to a real clustering dataset must separately record its source, licence, access requirements, and split design.
