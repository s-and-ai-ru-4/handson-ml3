# R33-T048: Chapter 2 Error-Analysis Example (`Experimenting with Attribute Combinations`)

This scoped teaching component accompanies the **Experimenting with Attribute Combinations** section of [`02_end_to_end_machine_learning_project.ipynb`](../../02_end_to_end_machine_learning_project.ipynb). It fits a deterministic CPU-only linear regressor on the engineered ratio attribute `x1 / x2` using training rows only, evaluates validation and test rows, and generates a structured error-analysis report with an injected wrong prediction for testability.

> **Scope & Synthetic Data Notice:** `fixture.csv` is a 6-row **deterministic formula fixture** (`target = 2 * x1 + 1`, `x2 = 1`) created strictly for error-analysis pipeline verification. It is **not** California Housing or any real-world/clinical dataset, and passing checks must not be cited as evidence of real-world or clinical performance.

## Data Contract (`fixture.csv`)

| Field | Type / Constraint | Description |
| :--- | :--- | :--- |
| `record_id` | unique non-empty `str` | `r1..r4` (train), `r5` (val), `r6` (test) |
| `x1` | finite numeric | `[0, 1, 2, 3, 4, 5]` |
| `x2` | non-zero finite numeric | `[1, 1, 1, 1, 1, 1]` |
| `target` | finite numeric | `2 * x1 + 1` (`[1, 3, 5, 7, 9, 11]`) |

### Explicit Train / Validation / Test Split Design

- `train`: `r1`, `r2`, `r3`, `r4`
- `val`: `r5`
- `test`: `r6`

## Error-Analysis Report Contract

- Unperturbed predictions match `target = 2 * x1 + 1` exactly (`r5 -> 9.0`, `r6 -> 11.0`) and are omitted from `error_rows`.
- Injecting one deliberate wrong prediction on `r6` (`predicted=5.0`, `reason_category="deliberate_wrong_prediction"`) includes `r6` in `error_rows` while keeping `r5` absent, and ensures `summary.error_count == len(error_rows) == sum(summary.counts_by_reason.values())`.

## Environment & Prerequisites

- **Python:** `3.9.6` (standard library only; offline, CPU-only).

## Running the Check

```bash
python3 -m unittest discover -s course-labs/r33-t048 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- Evaluates a 1D engineered ratio (`x1 / x2`) on a 6-row synthetic formula fixture; division by `x2 == 0` raises `ErrorAnalysisError`.
- Any optional real-data extension must separately document its dataset source, licence, access requirements, and split design before training or evaluation.
