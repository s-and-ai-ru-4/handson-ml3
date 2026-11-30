# R33-T046: Chapter 6 Reproducible Configuration (`Decision Trees Have High Variance`)

This scoped teaching component accompanies the **Decision Trees Have High Variance** section of [`06_decision_trees.ipynb`](../../06_decision_trees.ipynb). It provides a JSON-serializable, strictly validated configuration and deterministic CPU-only Gini decision tree pipeline over an 8-row synthetic classification fixture.

> **Scope & Synthetic Data Notice:** `fixture.csv` is a synthetic 8-row classification fixture created strictly for **pipeline and configuration reproducibility verification**. These rows are **not** observations from the named real dataset (Iris or any real-world/clinical dataset), and passing checks must not be cited as evidence of real-world or clinical performance.

## Data Contract (`fixture.csv`)

| Field | Type / Constraint | Description |
| :--- | :--- | :--- |
| `record_id` | unique non-empty `str` | Stable row ID (`r1`..`r8`) |
| `group_id` | non-empty `str` | Stable group ID (`g1`, `g2`, `g3`) |
| `x1` | finite numeric (`0..7`) | Primary feature (`[0, 1, 2, 3, 4, 5, 6, 7]`) |
| `x2` | finite numeric (`1`) | Constant second feature (`1`) |
| `label` | `int` in `{0, 1}` | Binary label (`[0, 0, 0, 0, 1, 1, 1, 1]`) |

### Fixed Stratified Group-Disjoint Split Design

| Split | Groups | Record IDs | Label Counts (`0` / `1`) |
| :--- | :--- | :--- | :--- |
| `train` | `g1` | `r1, r4, r5, r8` | `2` / `2` |
| `val` | `g2` | `r2, r6` | `1` / `1` |
| `test` | `g3` | `r3, r7` | `1` / `1` |

## Serializable Configuration Schema

`pipeline.py` serializes configurations as JSON (never pickle) with strict allowlist validation for:
- `schema_version`: `"1.0.0"`
- `seed`: non-negative `int` (default `42`)
- `feature_ordering`: ordered non-empty subset of `["x1", "x2"]`
- `split_ids`: disjoint `train`, `val`, `test` record ID lists (checked for group leakage)
- `algorithm_settings`: `model_type`, `criterion`, `splitter`, `max_depth`, `min_samples_split`, `min_samples_leaf`

Unknown fields, unsupported versions, overlapping splits/groups, contradictory hyperparameters (`min_samples_split < 2 * min_samples_leaf`), and incompatible input shapes raise `ConfigurationError`.

## Environment & Prerequisites

- **Python:** `3.9.6` (standard library only; offline, CPU-only, no NumPy/scikit-learn or paid service required).

## Running the Check

```bash
python3 -m unittest discover -s course-labs/r33-t046 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- Demonstrates configuration reproducibility and schema/shape rejection on a deterministic 8-row synthetic fixture (`x1 <= 3.5 -> 0`, `x1 > 3.5 -> 1`).
- Any optional real-data extension must separately document its dataset source, licence, access requirements, and group/stratified split design before model training or evaluation.
