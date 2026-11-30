# R33-T059 record-order robustness

Chapter 13's “Compressed TFRecord Files” section writes and reads a
GZIP-compressed record. This companion lab uses a small JSON fixture to check
whether predictions stay attached to the right records when the input
sequence changes.
[Chapter 13 notebook](../../13_loading_and_preprocessing_data.ipynb#compressed-tfrecord-files)
· [Assignment #4](https://github.com/s-and-ai-ru-4/handson-ml3/issues/4)

## Data contract

[fixture.json](fixture.json) declares `data_kind` as `"synthetic"`. It contains
exactly six image records and a `splits` mapping that declares their groups.
Every group appears in exactly one split and has at least one record.

| Record field | Contract |
| --- | --- |
| `record_id` | Unique nonempty string without surrounding whitespace |
| `group_id` | Nonempty string without surrounding whitespace, declared in `splits` |
| `pixels` | Four rows of four grayscale integers in the inclusive range 0 to 255 |
| `label` | Integer 0 for all black or integer 1 for a white top-left to bottom-right diagonal on black |

| Split | Group ID | Record IDs |
| --- | --- | --- |
| Train | `train-group` | `train-black`, `train-diagonal` |
| Validation | `validation-group` | `validation-black`, `validation-diagonal` |
| Test | `test-group` | `test-black`, `test-diagonal` |

`load_fixture` rejects invalid JSON and duplicate object keys.
`predict_fixture` validates the same schema before fitting. Missing or
unknown fields, incompatible image dimensions, invalid pixel values,
duplicate record IDs, and overlapping or undeclared split groups raise
`ValueError`.

## Method and property

The classifier sums the four main-diagonal pixels per image and fits an
exact arithmetic mean of the sums for each label using only the training
group. The means must differ. Prediction chooses the label with the closer
mean, using label 0 for an exact tie. The checked-in training fixture gives
class means of 0 and 1020. Each result has `record_id`, `split`, and
`predicted_label` and follows the supplied record sequence.

The perturbation reorders whole records. Each record retains its ID, group,
pixels and label. The pipeline fits and predicts again in the new input
order. After aligning the two output lists by `record_id`, every
`predicted_label` and `split` must match exactly. The images are independent,
so the shuffle changes sequence position without changing the data or any
temporal order. The seed 5 shuffle exercises this check, and a bounded test
verifies all 720 permutations of the same six records.

## Run the checks

From the repository root, create and activate a Python virtual environment.
The lab uses the Python standard library. The recorded runs used CPython
3.12.14 with Python socket operations blocked.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m unittest discover -s course-labs/r33-t059 -p "test_*.py"
```

To reproduce the ID alignment, run from the repository root.

```sh
cd course-labs/r33-t059
python3 - <<'PY'
from random import Random
from pipeline import load_fixture, predict_fixture

fixture = load_fixture("fixture.json")
original = predict_fixture(fixture)
records = fixture["records"].copy()
Random(5).shuffle(records)
shuffled = predict_fixture(dict(fixture, records=records))
assert [row["record_id"] for row in original] != [row["record_id"] for row in shuffled]
assert {row["record_id"]: row for row in original} == {row["record_id"]: row for row in shuffled}
print("All six predictions and split assignments agree by record ID.")
PY
```

## Synthetic verification results

The seed 5 shuffle changed the output sequence, while all six labels and
split assignments matched by ID. All 720 permutations passed. Each of the
four recorded malformed inputs was rejected. All 16 tests passed. Changing
the expected black-image label produced three assertion failures and exit
status 1. Restoring the expectation returned exit status 0.
[Recorded checks and results](../../work/R33-T059/README.md)

The fixture repeats two pixel patterns across three disjoint groups. The
results verify record-order invariance for this fixture only. They provide
no evidence about adversarial inputs, pixel perturbations, TFRecord
compression, or real-world and clinical performance.
