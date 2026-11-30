# R33-T045: Explicit Float32 Image Preprocessing Contract

> Accompanies [`14_deep_computer_vision_with_cnns.ipynb`](../../14_deep_computer_vision_with_cnns.ipynb) (**CNN Architectures**).

## 1. Objective

Implement an explicit preprocessing contract for `4×4` grayscale images that converts pixel values from `[0, 255]` to IEEE-754 `float32` in `[0.0, 1.0]` with an explicit trailing channel axis `(N, 4, 4, 1)`, rejects invalid dimensions or out-of-range pixels, prevents fitting through the public `transform` interface, and rejects held-out split contamination.

## 2. Synthetic Dataset & Data Contract (`fixture.json`)

Six simulated `4×4` grayscale images (`0` background, `255` white diagonal):

| record_id | group_id | pattern | label | split |
|---|---|---|---:|---|
| img_1 | g_train | all zeros (`0`) | 0 | train |
| img_4 | g_train | white diagonal (`255`) | 1 | train |
| img_2 | g_val | all zeros (`0`) | 0 | validation |
| img_5 | g_val | white diagonal (`255`) | 1 | validation |
| img_3 | g_test | all zeros (`0`) | 0 | test |
| img_6 | g_test | white diagonal (`255`) | 1 | test |

Contract rules enforced by `pipeline.py`:
- Input schema: `(record_id, group_id, pixels, label)` where `pixels` must be a `4×4` matrix of finite real values in `[0, 255]` (excluding `bool`, `str`, `NaN`, `Inf`, and mismatched shapes like `3×4`, `4×3`, `4×4×3`, or 1D lists).
- Output tensor contract: `dtype = "float32"`, `shape = (N, 4, 4, 1)`, values quantized to IEEE-754 single-precision `float32` in `[0.0, 1.0]`, packed into `N * 4 * 4 * 1 * 4` bytes.
- Split isolation & read-only inference: `ImagePreprocessingContract.fit(train)` locks training record/group IDs; `transform(held_out)` cannot refit state and rejects any overlapping `record_id` or `group_id`.

> **Synthetic Data Notice:** `fixture.json` is a synthetic CPU smoke fixture created strictly for preprocessing contract verification. It is **not** Fashion MNIST (used in Chapter 14) and is not evidence of real-world or clinical performance.

## 3. Verification & Prerequisites

Run the automated check from the repository root:

```bash
python3 -m unittest discover -s course-labs/r33-t045 -p "test_*.py" -v
```

Runtime & prerequisites:
- Python `3.14.5` using the Python standard library only (`array`, `copy`, `dataclasses`, `json`, `math`, `numbers`, `pathlib`, `random`, `struct`, `typing`, `unittest`).
- No NumPy, TensorFlow, GPU, network access, or external dataset is required.

Verification evidence (`inputs.json`, `expected_results.json`, `actual_results.json`, `tool_versions.txt`, `test_runs.log`) is recorded under `work/R33-T045/` for the organisation-fork PR (to be omitted from any later upstream PR).

## 4. Limits & Real-Data Extension Policy

These synthetic fixture checks validate tensor shape, dtype, scaling bounds, and contamination guards only. Any optional real-data extension (such as Fashion MNIST) must separately document its source, licence, access requirements, and group/split design.
