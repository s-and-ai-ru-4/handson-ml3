# R33-T034: Chapter 16 Metric Verification & Cross-Check

This scoped teaching component accompanies the **Generating Fake Shakespearean Text** section of [`16_nlp_with_rnns_and_attention.ipynb`](../../16_nlp_with_rnns_and_attention.ipynb). It implements and independently cross-checks binary and macro classification metrics (plus an explicit MAE regression reference) with documented averaging and zero-denominator behavior.

> **Scope & Synthetic Data Notice:** `fixture.csv` contains six fictional text records (`t1`..`t6`) created strictly as a pipeline metric fixture. It is **not** a Shakespeare or real-world NLP corpus, and passing checks verify evaluation math only—never real-world or clinical performance.

## Data Contract (`fixture.csv`)

Schema: `(record_id, text, label)`

| `record_id` | `text` | `label` | Split |
| :--- | :--- | ---: | :--- |
| `t1` | `red apple` | 1 | `train` |
| `t2` | `green apple` | 1 | `val` |
| `t3` | `blue sky` | 0 | `train` |
| `t4` | `dark sky` | 0 | `val` |
| `t5` | `red fruit` | 1 | `test` |
| `t6` | `blue cloud` | 0 | `test` |

## Averaging & Zero-Denominator Contract

- **Binary averaging (`averaging="binary"`):** Computes precision, recall, and F1 for `positive_label=1`.
- **Macro averaging (`averaging="macro"`):** Computes the unweighted arithmetic mean of per-class metrics across `(0, 1)`.
- **Zero-denominator handling:** When `TP + FP == 0` (precision), `TP + FN == 0` (recall), or `precision + recall == 0` (F1), `zero_division=0.0` returns `0.0` and sets the corresponding `zero_denominator_flags` boolean to `True`; `zero_division="raise"` raises `ZeroDivisionError`.
- **Canonical checks verified:**
  - Classification: `truth=[1, 1, 0, 0]`, `pred=[1, 0, 1, 0]` → `precision = recall = f1 = 0.5` (confirmed by two independent implementations).
  - Regression reference: `truth=[1, 2, 3]`, `pred=[1, 3, 2]` → `MAE = 2/3`.

## Environment & Prerequisites

- **Python:** `3.9.6` (standard library only; no TensorFlow, scikit-learn, or external service required).
- **Seed / Bounds:** `SEED = 42`, `MAX_RECORDS = 32`, CPU-only, offline.

## Running the Check

```bash
python3 -m unittest discover -s course-labs/r33-t034 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- This lab verifies metric formulas, averaging semantics, and zero-denominator flags on a 6-row synthetic fixture.
- Any extension to a real text corpus must separately record its source, licence, access requirements, and split design.
