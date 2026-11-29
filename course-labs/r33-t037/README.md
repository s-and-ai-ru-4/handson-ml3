# R33-T037: Reproducible Sequence Configuration (Chapter 15 LSTMs)

This directory adds a small configuration and replay check alongside the "LSTMs" section of [`15_processing_sequences_using_rnns_and_cnns.ipynb`](../../15_processing_sequences_using_rnns_and_cnns.ipynb). It verifies that saving and reloading a JSON config reproduces identical chronological splits and one-step predictions, while rejecting unknown keys, shuffled splits, and mismatched window shapes.

> **Scope note:** `fixture.csv` contains 10 synthetic daily numbers built strictly to verify config serialization and split contracts. It is not ridership or sensor data, and outputs on this fixture are not evidence of real-world or clinical forecasting performance.

## Data Contract (`fixture.csv`) and Split Layout

Schema: `(record_id, timestamp, value)` across 10 consecutive calendar days (`2025-01-01` through `2025-01-10`) with values `[10, 12, 11, 13, 15, 14, 16, 18, 17, 19]` and IDs `d1..d10`:

- **Training (`d1..d6`):** `[10, 12, 11, 13, 15, 14]` (fits normalization stats and linear readout on 2-step windows `(d1,d2)->d3` through `(d4,d5)->d6`).
- **Validation (`d7..d8`):** `[16, 18]` (evaluated from chronological 2-step history windows `[15, 14]` and `[14, 16]`).
- **Test (`d9..d10`):** `[17, 19]` (evaluated from `[16, 18]` and `[18, 17]`).

Shuffling is forbidden (`shuffle: false`), and `validate_config` checks that `train + val + test` matches the exact chronological order in `fixture.csv`.

## Configuration Fields and Results

`config.json` records `schema_version` (`"1.0"`), `seed` (`42`), `is_synthetic_fixture` (`true`), `feature_ordering` (`["lag_2", "lag_1"]`), `split_ids`, `algorithm_settings` (`cell_type`, `window_size`, `hidden_units`, `forget_bias`, `shuffle`), and `environment` (`python_version`, `platform`, `dependencies`).

- **Reproduced predictions (`seed=42`):** validation `[14.359941, 14.828035]` (`MAE = 2.406012`), test `[15.259939, 15.201499]` (`MAE = 2.769281`).
- **Validation checks:** Unknown top-level or nested keys, `shuffle=True`, `len(feature_ordering) != window_size`, out-of-order `split_ids`, and input windows whose width does not equal `window_size=2` all raise `ValueError`.
- **Limits and real-data extensions:** Because the single scalar LSTM cell uses bounded `tanh`/`sigmoid` gates normalized on `d1..d6` (`10..15`), upward drift in `d7..d10` (`16..19`) pushes the cell toward gate saturation. Any optional extension on a real time-series dataset must separately document its data source, license, access rules, and chronological split design.

## Prerequisites & Running Checks

- Python 3.10+ in a virtual environment (standard library only; no third-party packages, credentials, or GPU needed).

Run from the repository root:

```bash
python3 -m unittest discover -s course-labs/r33-t037 -p "test_*.py"
```
