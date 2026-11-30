# R33-T056 saved prediction pipeline

Chapter 17's Variational Autoencoder uses Keras to encode, sample and reconstruct
28×28 Fashion MNIST images. This companion lab focuses on the saved-model interface.
It uses a deterministic nearest-centroid classifier and six synthetic 4×4 images
to verify schema validation, persistence and standalone inference.
[Chapter 17 notebook](../../17_autoencoders_gans_and_diffusion_models.ipynb#variational-autoencoder)
· [Assignment #1](https://github.com/s-and-ai-ru-4/handson-ml3/issues/1)

## Data contract

[fixture.json](fixture.json) declares `data_kind` as `synthetic`, maps split names
to group IDs under `splits`, and stores the images under `records`. Each record
has exactly four fields.

| Field | Contract |
| --- | --- |
| `record_id` | Unique nonempty string without surrounding whitespace |
| `group_id` | Nonempty string without surrounding whitespace, declared once in the split mapping |
| `pixels` | Four rows of four grayscale integers in the inclusive range 0 to 255 |
| `label` | Integer 0 for all black or integer 1 for a white top-left to bottom-right diagonal on black |

The six records contain one image of each class per split.

| Split | Group ID | Record IDs |
| --- | --- | --- |
| Train | `train-group` | `train-black`, `train-diagonal` |
| Validation | `validation-group` | `validation-black`, `validation-diagonal` |
| Test | `test-group` | `test-black`, `test-diagonal` |

`predict(model, request)` accepts an object with exactly one key, `pixels`, using
the same 4×4 schema. It returns a `label` of 0 or 1 and a signed `score` in
`[-1, 1]`. Invalid requests and incompatible model artifacts raise `ValueError`
with the invalid field or version in the message. Missing files raise
`FileNotFoundError`. The JSON loaders reject malformed JSON, duplicate keys and
non-finite numbers.

## Fit, save and predict

`fit_model` validates the fixture, flattens each image in row-major order, divides
pixel values by 255, and averages the normalized pixels by label using the train
group only. Validation and test records are used in smoke checks. Fitting and
prediction are deterministic. The test that shuffles input records uses seed 42.

`save_model` writes UTF-8 JSON. Model version 1 specifies the algorithm, height,
width and pixel scale in `config`, and two 16-value normalized centroids in
`parameters.centroids`. `load_model` checks this schema before returning the
model. Prediction computes the mean squared distance to each centroid and
subtracts the class 1 distance from the class 0 distance. A positive score
selects label 1. A zero or negative score selects label 0.

From the repository root, create and activate a Python virtual environment and
run the CPU-only checks. The lab uses the Python standard library. The recorded
runs used CPython 3.12.14.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m unittest discover -s course-labs/r33-t056 -p "test_*.py"
```

To make a prediction from the checked-in model, run the following from the
repository root. The inference path reads only the model and supplied pixels
and runs without a fixture, internet access or credentials.

```sh
cd course-labs/r33-t056
python3 - <<'PY'
from pipeline import load_model, predict

model = load_model("model.json")
print(predict(model, {"pixels": [[0] * 4 for _ in range(4)]}))
PY
```

## Results and limitations

All six fixture labels matched before and after saving and reloading.
Black images scored `-0.25` and white-diagonal images scored `0.25` in every
split. The maximum absolute score difference after reloading was `0.0` with
an absolute tolerance of `1e-12`. All 16 tests passed. Changing the expected
black label produced three assertion failures and exit status 1. Restoring
the expectation returned the suite to exit status 0.
[Recorded checks and results](../../work/R33-T056/README.md)

The group IDs are disjoint, but both pixel patterns recur in every split. The
results verify the teaching interface on these two patterns only. The classifier
has no VAE encoder, latent sampling, decoder or reconstruction objective. The
fixture provides no estimate of performance on Fashion MNIST, real-world images
or clinical data.
