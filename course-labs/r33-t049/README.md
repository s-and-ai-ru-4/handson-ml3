# R33-T049: Chapter 12 Robustness & Type-Conversion Fixture (`Type Conversions`)

This scoped teaching component accompanies the **Type Conversions** section of [`12_custom_models_and_training_with_tensorflow.ipynb`](../../12_custom_models_and_training_with_tensorflow.ipynb). It tests bounded robustness properties on a synthetic 4×4 grayscale image interface:
1. Valid record-order permutation with stable `record_id`s preserves aligned classification results (and refuses to randomize `is_time_ordered=True` sequences).
2. Explicit `uint8 -> float32_unit` conversion preserves predictions, while missing fields, shape mismatches, boolean pixels, and implicit mixed-dtype inputs fail clearly.

> **Scope & Synthetic Data Notice:** `fixture.json` contains six synthetic 4×4 grayscale images for **pipeline verification only**. These tests verify only the stated bounded transformations and do **not** claim broad adversarial robustness or real-world/clinical performance.

## Data Contract (`fixture.json`)

| Field | Type / Constraint | Description |
| :--- | :--- | :--- |
| `record_id` | unique non-empty `str` | `img_01`..`img_06` |
| `group_id` | non-empty `str` | `g1` (train), `g2` (val), `g3` (test) |
| `pixels` | `4×4` matrix of `int` in `[0, 255]` (`uint8`) | 3 all-zero images (`label=0`) and 3 white-diagonal `255` images (`label=1`) |
| `label` | `int` in `{0, 1}` | Binary class label |

## Environment & Prerequisites

- **Python:** `3.9.6` (standard library only; offline, CPU-only).

## Running the Check

```bash
python3 -m unittest discover -s course-labs/r33-t049 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- Covers only record-order permutation with ID alignment and strict `uint8`/`float32_unit` shape and dtype enforcement on 4×4 synthetic images.
- Any optional real-data extension must separately document its dataset source, licence, access requirements, and split design before training or evaluation.
