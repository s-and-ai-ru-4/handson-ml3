# R33-T050: Chapter 13 Bounded CPU Smoke Run (`Putting Everything Together + Prefetching`)

This scoped teaching component accompanies the **Putting Everything Together + Prefetching** section of [`13_loading_and_preprocessing_data.ipynb`](../../13_loading_and_preprocessing_data.ipynb). It implements a bounded offline CPU-only smoke test (`<= 32` samples, fixed seed `42`, `<= 1` epoch, `<= 20` update steps) simulating shuffle/map/batch/prefetch iteration over six 4×4 grayscale images and verifying finite outputs/loss, expected prediction shapes, and recorded step counts.

> **Scope & Synthetic Data Notice:** `fixture.json` contains six synthetic 4×4 grayscale images created strictly for **pipeline interface smoke testing**. It is **not** a real dataset, and passing checks verify interface correctness only—never useful accuracy or real-world/clinical performance. `ConstantBaselineModel` is explicitly labelled as a naive constant baseline (`is_naive_baseline = True`).

## Data Contract (`fixture.json`)

| Field | Type / Constraint | Description |
| :--- | :--- | :--- |
| `record_id` | unique non-empty `str` | `img_01`..`img_06` |
| `group_id` | non-empty `str` | `g1` (train), `g2` (val), `g3` (test) |
| `pixels` | `4×4` matrix of `int` in `[0, 255]` | 3 all-zero images (`label=0`) and 3 white-diagonal `255` images (`label=1`) |
| `label` | `int` in `{0, 1}` | Binary class label |

## Environment & Prerequisites

- **Python:** `3.9.6` (standard library only; offline, CPU-only, no GPU, credentials, or dataset download required).

## Running the Check

```bash
python3 -m unittest discover -s course-labs/r33-t050 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- Strictly bounded to `MAX_SAMPLES = 32`, `MAX_EPOCHS = 1`, `MAX_STEPS = 20` for fast CPU smoke verification.
- Any optional real-data extension must separately document its dataset source, licence, access requirements, and split design before training or evaluation.
