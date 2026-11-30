# R33-T031: Chapter 13 `tf.data` Image Schema Validator

This scoped teaching component accompanies the **The tf.data API** section of [`13_loading_and_preprocessing_data.ipynb`](../../13_loading_and_preprocessing_data.ipynb). It implements an offline, CPU-only schema contract validator for synthetic image records (`record_id`, `group_id`, `pixels`, `label`) that reports `record_id`, `field`, and `reason` for every failure without silently dropping records.

> **Scope & Synthetic Data Notice:** `fixture.json` contains six synthetic 4×4 grayscale images created strictly for pipeline contract verification. It is **not** a real dataset (such as Fashion-MNIST or medical imaging data), and passing checks indicate schema/pipeline verification only—never real-world or clinical model performance.

## Data Contract (`fixture.json`)

| Field | Type / Constraint | Description |
| :--- | :--- | :--- |
| `record_id` | non-empty unique `str` | Stable unique identifier (`img_01`..`img_06`) |
| `group_id` | non-empty `str` | Declared group identifier (`g1`, `g2`, `g3`) |
| `pixels` | `4×4` list of `int` in `[0, 255]` (excluding `bool`) | 3 all-zero images (`label=0`) and 3 white-diagonal (`255`) images (`label=1`) |
| `label` | `int` in `{0, 1}` (excluding `bool`) | Binary class label |

### Explicit Train / Validation / Test Split Design

Groups map strictly to disjoint splits:
- `train`: `g1` (`img_01`, `img_04`)
- `val`: `g2` (`img_02`, `img_05`)
- `test`: `g3` (`img_03`, `img_06`)

## Environment & Prerequisites

- **Python:** `3.9.6` (standard library only; no NumPy, TensorFlow, or external service required).
- **Seed / Bounds:** `SEED = 42`, `MAX_RECORDS = 32`, CPU-only, offline.

## Running the Check

```bash
python3 -m unittest discover -s course-labs/r33-t031 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- This validator verifies structural and value contracts on bounded 4×4 grayscale tensors; it does not train a TensorFlow model or benchmark I/O throughput.
- Any future extension to a real dataset must separately document the dataset's source, licence, access requirements, and group/patient/time split design before training or evaluation.
