# R33-T038: AdaBoost Error-Analysis Report (Chapter 7)

This directory adds a compact error-analysis module beside the "AdaBoost" section of [`07_ensemble_learning_and_random_forests.ipynb`](../../07_ensemble_learning_and_random_forests.ipynb). It trains a 3-round AdaBoost ensemble of decision stumps on a small CPU fixture and builds a row-level error report containing `record_id`, `expected_value`, `predicted_value`, and `reason_category`.

> **Scope note:** `fixture.csv` is an 8-row synthetic dataset built strictly for verifying error-reporting logic. It does not come from moons or any real dataset, and results here are pipeline verification rather than evidence of real-world or clinical performance.

## Fixture Contract (`fixture.csv`) and Split Design

Schema: `(record_id, group_id, x1, x2, label)`

| record_id | group_id | x1 | x2 | label | Split |
| :--- | :--- | ---: | ---: | ---: | :--- |
| s1 | grp_a | 0 | 1 | 0 | train |
| s2 | grp_c | 1 | 1 | 0 | val |
| s3 | grp_d | 2 | 1 | 0 | test |
| s4 | grp_b | 3 | 1 | 0 | train |
| s5 | grp_b | 4 | 1 | 1 | train |
| s6 | grp_c | 5 | 1 | 1 | val |
| s7 | grp_d | 6 | 1 | 1 | test |
| s8 | grp_a | 7 | 1 | 1 | train |

Splits are fixed, stratified (1:1 class balance in `train`, `val`, and `test`), and group-disjoint (`grp_a, grp_b` in `train`, `grp_c` in `val`, `grp_d` in `test`).

## Error Report Behavior and Limits

- **Clean vs injected test run:** On the linearly separable synthetic fixture, the 3-stump AdaBoost model (`learning_rate=0.5`, `seed=42`) classifies both test records (`s3 -> 0`, `s7 -> 1`) without mistakes (`error_count = 0`). To make the error report directly testable, `run_error_analysis` also builds an injected test report with `inject_wrong_id="s3"`, flipping `s3` from `0` to `1`.
- **Report invariants:** `s3` appears in `error_rows` with `expected_value=0`, `predicted_value=1`, and `reason_category="injected_prediction_override"`. The correct test record `s7` is excluded from `error_rows`, and `summary` counts (`total_evaluated=2`, `correct_count=1`, `error_count=1`, `false_positives=1`, `false_negatives=0`) match `len(error_rows)`.
- **Reason categories:** `boundary_margin`, `weak_ensemble_margin`, `out_of_train_range`, and `injected_prediction_override`.
- **Limits and real-data extensions:** Reason categories are heuristic buckets derived from 1D feature support and stump decision thresholds rather than causal explanations. Any optional extension using a real dataset must separately record its data source, license, access requirements, and split design.

## Prerequisites & Running Checks

- Python 3.10+ in a virtual environment (standard library only; no external packages, credentials, or GPU needed).

Run from the repository root:

```bash
python3 -m unittest discover -s course-labs/r33-t038 -p "test_*.py"
```
