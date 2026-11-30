# R33-T057 reproducible configuration

Chapter 13's “Using the Dataset with Keras” section builds separate training,
validation and test datasets from CSV files, sets a seed, and uses the splits
for fitting and evaluation. This lab checks that an explicit JSON configuration
can reconstruct the split membership, feature selection and predictions of a
small CPU-only pipeline. It uses six synthetic grayscale images.
[Chapter 13 notebook](../../13_loading_and_preprocessing_data.ipynb#using-the-dataset-with-keras)
· [Assignment #2](https://github.com/s-and-ai-ru-4/handson-ml3/issues/2)

## Data and configuration contracts

[fixture.json](fixture.json) has exactly three fields. `data_kind` is
`"synthetic"`, `group_ids` declares distinct groups, and `records` contains
the images. Every declared group has at least one record.

| Record field | Contract |
| --- | --- |
| `record_id` | Unique nonempty string without surrounding whitespace |
| `group_id` | Nonempty string without surrounding whitespace, listed in `group_ids` |
| `pixels` | Four rows of four grayscale integers in the inclusive range 0 to 255 |
| `label` | Integer 0 for all black or integer 1 for a white top-left to bottom-right diagonal on black |

| Split | Group ID | Record IDs in reconstruction order |
| --- | --- | --- |
| Train | `train-group` | `train-black`, `train-diagonal` |
| Validation | `validation-group` | `validation-black`, `validation-diagonal` |
| Test | `test-group` | `test-black`, `test-diagonal` |

[config.json](config.json) uses UTF-8 JSON and has these exact fields.

| Configuration field | Contract |
| --- | --- |
| `schema_version` | Integer 1 |
| `random_seed` | Integer from 0 through 2³²−1, set to 42 in the checked-in configuration |
| `input_shape` | `[4, 4]` with integer dimensions |
| `feature_order` | Ordered list of all 16 zero-based `[row, column]` coordinates, each listed once. The checked-in order is row-major |
| `split_ids` | Nonempty lists of group IDs keyed by `train`, `validation` and `test`. Every fixture group belongs to exactly one split |
| `algorithm` | `name` is `"max_mean_gap"`, `min_mean_gap` is an integer from 1 through 255, and `midpoint_tie_label` is integer 0 or 1 |

The loaders raise `ValueError` for invalid JSON, duplicate keys, unsupported
versions, and unexpected or missing fields. Reconstruction also checks that the
configuration and fixture agree on the group IDs, and that the training split
contains both labels and meets the minimum mean gap. Prediction accepts only
the pixel matrix and returns the integer label. Booleans and floats are rejected
where the schema requires integers.

## Reconstruction and checks

`reconstruct(config, fixture)` assigns whole groups using `split_ids` and sorts
records within each split by record ID. On the training split, it computes each
class's mean intensity at every feature and selects the feature with the largest
absolute gap. Features with the same gap are kept in the configured order.
For `n` tied features, the first draw `r` from `random.Random(random_seed)`
selects index `int(r * n)`. The exact midpoint of the two class means is the
threshold. Intensities above it take the label with the higher mean, intensities
below it take the other label, and exact equality uses `midpoint_tie_label`.
Validation and test rows are used only for checks.

Run from the repository root. The lab uses the Python standard library and was
verified with CPython 3.12.14. The recorded suite ran with Python socket
operations blocked.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m unittest discover -s course-labs/r33-t057 -p "test_*.py"
```

To load the configuration and see the test predictions, run from the repository root.

```sh
cd course-labs/r33-t057
python3 - <<'PY'
from pipeline import load_config, load_fixture, reconstruct

splits, classifier = reconstruct(load_config("config.json"), load_fixture("fixture.json"))
for record in splits["test"]:
    print(record["record_id"], classifier.predict(record["pixels"]))
PY
```

## Synthetic verification results

Seed 42 selected zero-based pixel `[2, 2]` with a threshold of `127.5`.
Saving and reloading the configuration reproduced the split membership,
record order, classifier parameters and all six labels exactly. Every black
image returned 0 and every white-diagonal image returned 1. All 17 tests
passed. Changing the expected black label produced three assertion failures
and exit status 1. Restoring the expectation returned exit status 0.
[Recorded checks and results](../../work/R33-T057/README.md)

The three groups contain the same two pixel patterns. A single pixel
distinguishes them, so these checks verify configuration reproducibility on
the synthetic fixture only. They provide no estimate of real-world or clinical
performance. The lab uses no Keras training, housing data or external services.
