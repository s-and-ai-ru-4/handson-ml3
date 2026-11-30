"""Fit, save and run the R33-T056 grayscale smoke-test classifier."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory


MODEL_VERSION = 1
HEIGHT = WIDTH = 4
PIXEL_MAX = 255
ROUND_TRIP_TOLERANCE = 1e-12
SPLITS = ("train", "validation", "test")


def _require_keys(value, keys, name):
    if type(value) is not dict or value.keys() != keys:
        raise ValueError(f"{name} must be an object with exactly these keys: {', '.join(sorted(keys))}")


def _require_id(value, name):
    if type(value) is not str or not value or value != value.strip():
        raise ValueError(f"{name} must be a nonempty string without surrounding whitespace")


def _validate_pixels(pixels, name):
    if type(pixels) is not list or len(pixels) != HEIGHT:
        raise ValueError(f"{name} must contain exactly {HEIGHT} rows")
    for row_index, row in enumerate(pixels):
        if type(row) is not list or len(row) != WIDTH:
            raise ValueError(f"{name}[{row_index}] must contain exactly {WIDTH} pixels")
        for column_index, pixel in enumerate(row):
            if type(pixel) is not int or not 0 <= pixel <= PIXEL_MAX:
                raise ValueError(
                    f"{name}[{row_index}][{column_index}] must be an integer in [0, {PIXEL_MAX}]"
                )


def _normalize(pixels):
    return [pixel / PIXEL_MAX for row in pixels for pixel in row]


def _validate_fixture(fixture):
    _require_keys(fixture, {"data_kind", "splits", "records"}, "fixture")
    if fixture["data_kind"] != "synthetic":
        raise ValueError("fixture.data_kind must be 'synthetic'")

    splits = fixture["splits"]
    _require_keys(splits, set(SPLITS), "fixture.splits")
    declared_groups = set()
    for split in SPLITS:
        groups = splits[split]
        if type(groups) is not list or not groups:
            raise ValueError(f"fixture.splits.{split} must be a nonempty list of group IDs")
        for group in groups:
            _require_id(group, f"fixture.splits.{split} group ID")
            if group in declared_groups:
                raise ValueError(f"group ID {group!r} is declared more than once across the splits")
            declared_groups.add(group)

    records = fixture["records"]
    if type(records) is not list or not records:
        raise ValueError("fixture.records must be a nonempty list")
    record_ids = set()
    used_groups = set()
    for index, record in enumerate(records):
        name = f"fixture.records[{index}]"
        _require_keys(record, {"record_id", "group_id", "pixels", "label"}, name)
        record_id, group_id = record["record_id"], record["group_id"]
        _require_id(record_id, f"{name}.record_id")
        _require_id(group_id, f"{name}.group_id")
        if record_id in record_ids:
            raise ValueError(f"duplicate record ID {record_id!r}")
        if group_id not in declared_groups:
            raise ValueError(f"record group ID {group_id!r} is missing from fixture.splits")
        record_ids.add(record_id)
        used_groups.add(group_id)
        _validate_pixels(record["pixels"], f"{name}.pixels")
        if type(record["label"]) is not int or record["label"] not in (0, 1):
            raise ValueError(f"{name}.label must be the integer 0 or 1")

    if used_groups != declared_groups:
        raise ValueError(f"declared group IDs have no records: {sorted(declared_groups - used_groups)}")


def _config():
    return {"algorithm": "nearest_centroid", "height": HEIGHT, "width": WIDTH, "pixel_max": PIXEL_MAX}


def _validate_model(model):
    _require_keys(model, {"version", "config", "parameters"}, "model")
    if type(model["version"]) is not int or model["version"] != MODEL_VERSION:
        raise ValueError(f"unsupported model version {model['version']!r}; expected {MODEL_VERSION}")

    config = model["config"]
    required = _config()
    _require_keys(config, required.keys(), "model.config")
    for field, expected in required.items():
        if type(config[field]) is not type(expected) or config[field] != expected:
            raise ValueError(f"model.config.{field} must be {expected!r}")

    parameters = model["parameters"]
    _require_keys(parameters, {"centroids"}, "model.parameters")
    centroids = parameters["centroids"]
    _require_keys(centroids, {"0", "1"}, "model.parameters.centroids")
    for label, centroid in centroids.items():
        if type(centroid) is not list or len(centroid) != HEIGHT * WIDTH:
            raise ValueError(f"centroid {label} must contain {HEIGHT * WIDTH} values")
        for index, value in enumerate(centroid):
            if type(value) not in (int, float) or not 0.0 <= value <= 1.0:
                raise ValueError(f"centroid {label}[{index}] must be a finite number in [0, 1]")


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key {key!r}")
        value[key] = item
    return value


def _reject_constant(value):
    raise ValueError(f"invalid JSON constant {value!r}")


def _read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as stream:
            return json.load(stream, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def load_fixture(path):
    """Read the UTF-8 fixture and validate its records and group assignments."""
    fixture = _read_json(path)
    _validate_fixture(fixture)
    return fixture


def fit_model(fixture):
    """Compute normalized pixel centroids using only declared training groups."""
    _validate_fixture(fixture)
    train_groups = set(fixture["splits"]["train"])
    samples = {"0": [], "1": []}
    for record in fixture["records"]:
        if record["group_id"] in train_groups:
            samples[str(record["label"])].append(_normalize(record["pixels"]))

    centroids = {}
    for label, images in samples.items():
        if not images:
            raise ValueError(f"training split must contain at least one record for label {label}")
        centroids[label] = [math.fsum(column) / len(images) for column in zip(*images)]
    return {"version": MODEL_VERSION, "config": _config(), "parameters": {"centroids": centroids}}


def save_model(model, path):
    """Validate and atomically write model configuration and parameters as JSON."""
    _validate_model(model)
    destination = Path(path)
    with TemporaryDirectory(dir=destination.parent) as directory:
        temporary = Path(directory) / "model.json"
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(model, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(destination)


def load_model(path):
    """Load and validate a UTF-8 model JSON artifact."""
    model = _read_json(path)
    _validate_model(model)
    return model


def predict(model, request):
    """Return the class label and signed distance margin for one grayscale image."""
    _validate_model(model)
    _require_keys(request, {"pixels"}, "request")
    _validate_pixels(request["pixels"], "request.pixels")
    image = _normalize(request["pixels"])
    centroids = model["parameters"]["centroids"]
    distances = [
        math.fsum((pixel - reference) ** 2 for pixel, reference in zip(image, centroids[label]))
        / len(image)
        for label in ("0", "1")
    ]
    score = distances[0] - distances[1]
    return {"label": int(score > 0.0), "score": score}
