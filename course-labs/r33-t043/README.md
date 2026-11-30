# R33-T043: Minimal Baseline Comparison for 4×4 Grayscale Images

> Accompanies [`11_training_deep_neural_networks.ipynb`](../../11_training_deep_neural_networks.ipynb) (**Nonsaturating Activation Functions**).

## 1. Objective

Implement the simplest honest image-classification baseline (`MajorityClassBaseline`, marked `is_naive_baseline=True`) and compare it against a deterministic CPU-only `LeakyReLUClassifier` (`alpha=0.2`, `seed=42`). Both models fit parameters exclusively on training data and evaluate predictions and accuracy on fixed, group-disjoint held-out validation and test splits.

## 2. Synthetic Dataset & Data Contract (`fixture.json`)

Six simulated `4×4` grayscale images (`0` for background, `255` on diagonal):

| record_id | group_id | pattern | label | split |
|---|---|---|---:|---|
| img_1 | g_train_a | all zeros (`0`) | 0 | train |
| img_2 | g_train_a | all zeros (`0`) | 0 | train |
| img_4 | g_train_b | white diagonal (`255`) | 1 | train |
| img_5 | g_val | white diagonal (`255`) | 1 | validation |
| img_3 | g_test | all zeros (`0`) | 0 | test |
| img_6 | g_test | white diagonal (`255`) | 1 | test |

Contract rules:
- Schema: `(record_id, group_id, pixels, label)`.
- `pixels` must be a `4×4` numeric grid with finite values in `[0, 255]`, scaled internally to `[0.0, 1.0]`.
- `record_id` must be unique; `group_id` assignments must be strictly disjoint across `train`, `validation`, and `test`.
- Calling `predict` on held-out records cannot refit or mutate training statistics.

> **Synthetic Data Notice:** `fixture.json` is a synthetic CPU smoke fixture created strictly for baseline-comparison verification. It is **not** Fashion MNIST (used in Chapter 11) and is not evidence of real-world or clinical performance.

## 3. Baseline vs Model Results (Pipeline Verification)

With `train = [img_1, img_2, img_4]` (`{0: 2, 1: 1}`):
- **`MajorityClassBaseline`** (`is_naive_baseline=True`): predicts majority class `0` for all held-out records:
  - Validation (`[img_5]`, `y_true=[1]`): `y_pred=[0]`, `accuracy=0.0`
  - Test (`[img_3, img_6]`, `y_true=[0, 1]`): `y_pred=[0, 0]`, `accuracy=0.5`
- **`LeakyReLUClassifier`** (`seed=42`, `is_naive_baseline=False`): fit on `train` only:
  - Validation (`[img_5]`, `y_true=[1]`): `y_pred=[1]`, `accuracy=1.0`
  - Test (`[img_3, img_6]`, `y_true=[0, 1]`): `y_pred=[0, 1]`, `accuracy=1.0`

## 4. Verification & Prerequisites

Run the automated check from the repository root:

```bash
python3 -m unittest discover -s course-labs/r33-t043 -p "test_*.py" -v
```

Runtime & prerequisites:
- Python `3.14.5` using the Python standard library only (`collections`, `copy`, `json`, `math`, `numbers`, `pathlib`, `random`, `typing`, `unittest`).
- No NumPy, TensorFlow, GPU, network access, or external dataset is required.

Verification evidence (`inputs.json`, `expected_results.json`, `actual_results.json`, `tool_versions.txt`, `test_runs.log`) is saved under `work/R33-T043/` for the organisation-fork PR (to be omitted from any later upstream PR).

## 5. Limits & Real-Data Extension Policy

Synthetic fixture accuracy reflects pipeline verification only, not generalization to real vision benchmarks. Any optional real-data extension (e.g., Fashion MNIST) must separately document its source, licence, access requirements, and leak-free split design.
