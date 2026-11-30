# R33-T060 Float32 image preprocessing

Chapter 19's “Querying TF Serving through the REST API” section serializes
prepared test images into an `instances` request to TensorFlow Serving. This
companion lab checks a small image preprocessing contract in memory on six
synthetic images.
[Chapter 19 notebook](../../19_training_and_deploying_at_scale.ipynb#querying-tf-serving-through-the-rest-api)
· [Assignment #5](https://github.com/s-and-ai-ru-4/handson-ml3/issues/5)

## Data contract

[fixture.json](fixture.json) declares `data_kind` as `"synthetic"` and contains
six records. Its `splits` mapping declares the groups for training,
validation and test. Each group belongs to exactly one split and has at
least one record.

| Record field | Contract |
| --- | --- |
| `record_id` | Unique nonempty string without surrounding whitespace |
| `group_id` | Nonempty string without surrounding whitespace, declared in `splits` |
| `pixels` | Four rows of four grayscale integers in the inclusive range 0 through 255 |
| `label` | Integer 0 for a black image or integer 1 for a white top-left to bottom-right diagonal on black |

| Split | Group ID | Record IDs |
| --- | --- | --- |
| Train | `train-group` | `train-black`, `train-diagonal` |
| Validation | `validation-group` | `validation-black`, `validation-diagonal` |
| Test | `test-group` | `test-black`, `test-diagonal` |

`load_fixture(path)` reads strict UTF-8 JSON. `transform_fixture(fixture)`
checks the entire fixture before transforming any image. Duplicate record IDs,
overlapping split groups, malformed records, and invalid pixel inputs raise
`ValueError`. Each split's output preserves its records' IDs, groups, labels
and order.

## Preprocessing method

`transform(pixels)` divides each pixel by the fixed constant 255, then stores
the result as an IEEE 754 binary32 value using the standard-library
`struct` module. It returns a read-only, contiguous `memoryview` with buffer
format `f`, 4-byte items and shape `(4, 4, 1)` in row, column, channel order.
Each output occupies 64 bytes. Calling `.tolist()` exposes the values for
inspection or JSON serialization. The Float32 dtype belongs to the buffer.

The public transform takes only one image. It has no fitting operation,
learned state, or access to split membership. It applies the same scale to
training, validation and test images, independently of their labels and of
previous calls. `transform_fixture` enforces split isolation separately.

## Run the checks

From the repository root, use Python 3 in a virtual environment. The lab uses
the Python standard library and requires no package installation. The
recorded runs used CPython 3.12.14 with Python socket operations blocked.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m unittest discover -s course-labs/r33-t060 -p "test_*.py"
```

To inspect a transformed image, run from the repository root.

```sh
cd course-labs/r33-t060
python3 - <<'PY'
from pipeline import load_fixture, transform_fixture

splits = transform_fixture(load_fixture("fixture.json"))
image = splits["test"][1]["image"]
print(image.format, image.itemsize, image.shape)
print(image.tolist())
PY
```

## Synthetic verification results

All six images had shape `(4, 4, 1)` and 4-byte Float32 elements. The black
pixels became exactly `0.0` and the white pixels became exactly `1.0`.
The midrange probe `128 / 255` rounded to binary32 bits `0x3f008081`.
The probe was bit-for-bit identical before and after held-out calls, and
the deliberate split contamination was rejected before any image was
transformed. All 17 tests passed. Changing the expected white-pixel value
from `1.0` to `0.0` caused three assertion failures and exit status 1.
Restoring it returned exit status 0.
[Recorded checks and results](../../work/R33-T060/README.md)

The fixture contains two repeated pixel patterns. These checks verify local
preprocessing and declared split isolation on the synthetic fixture only.
They provide no estimate of model accuracy or real-world or clinical
performance. Serving behavior and MNIST are outside the lab's scope.
