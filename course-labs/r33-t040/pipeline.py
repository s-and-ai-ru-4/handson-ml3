"""Saved JSON image classification and localization interface (Chapter 14)."""

import json
import math
from pathlib import Path

SEED = 42
ARTIFACT_VERSION = "1.0"
IMAGE_HEIGHT = 4
IMAGE_WIDTH = 4
PIXEL_MIN = 0.0
PIXEL_MAX = 255.0
TOLERANCE = 1e-9

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.json"
DISALLOWED_SUFFIXES = {".pkl", ".pickle", ".dill", ".joblib"}

GROUP_TO_SPLIT = {
    "g_train": "train",
    "g_val": "val",
    "g_test": "test",
}


def _check_safe_json_path(path):
    p = Path(path)
    if p.suffix.lower() in DISALLOWED_SUFFIXES:
        raise ValueError(
            f"Refusing unsafe pickle/binary extension '{p.suffix}'; use JSON only."
        )
    return p


def validate_image_pixels(pixels, height=IMAGE_HEIGHT, width=IMAGE_WIDTH):
    if not isinstance(pixels, list) or len(pixels) != height:
        raise ValueError(f"Expected {height}x{width} pixel grid, got {type(pixels).__name__}.")

    normalized = []
    for r_idx, row in enumerate(pixels):
        if not isinstance(row, list) or len(row) != width:
            raise ValueError(f"Row {r_idx} does not have width {width}.")
        clean_row = []
        for val in row:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Non-numeric pixel value: {val!r}")
            fval = float(val)
            if not math.isfinite(fval) or fval < PIXEL_MIN or fval > PIXEL_MAX:
                raise ValueError(f"Pixel value {val!r} outside [{PIXEL_MIN}, {PIXEL_MAX}].")
            clean_row.append(fval / PIXEL_MAX)
        normalized.append(clean_row)
    return normalized


def load_fixture(json_path=FIXTURE_PATH):
    path = _check_safe_json_path(json_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("is_synthetic_fixture") is not True:
        raise ValueError("Fixture must declare is_synthetic_fixture=true.")

    records = payload.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Fixture must contain a non-empty 'records' list.")

    validated = []
    seen_ids = set()
    for raw in records:
        for key in ("record_id", "group_id", "pixels", "label"):
            if key not in raw:
                raise ValueError(f"Fixture record missing '{key}'.")
        rec_id = raw["record_id"]
        grp_id = raw["group_id"]
        if not isinstance(rec_id, str) or not rec_id.strip():
            raise ValueError("record_id must be a non-empty string.")
        if rec_id in seen_ids:
            raise ValueError(f"Duplicate record_id: {rec_id}")
        seen_ids.add(rec_id)
        if not isinstance(grp_id, str) or not grp_id.strip():
            raise ValueError(f"Invalid group_id in {rec_id}")

        validate_image_pixels(raw["pixels"])
        lbl = raw["label"]
        if isinstance(lbl, bool) or lbl not in (0, 1):
            raise ValueError(f"Label must be 0 or 1 in {rec_id}")

        validated.append(
            {
                "record_id": rec_id,
                "group_id": grp_id,
                "pixels": raw["pixels"],
                "label": int(lbl),
            }
        )
    return validated


def split_fixture(records):
    splits = {"train": [], "val": [], "test": []}
    for rec in records:
        grp = rec["group_id"]
        if grp not in GROUP_TO_SPLIT:
            raise ValueError(f"Unknown group_id: {grp}")
        splits[GROUP_TO_SPLIT[grp]].append(rec)

    for name, subset in splits.items():
        if not subset or {r["label"] for r in subset} != {0, 1}:
            raise ValueError(f"Split '{name}' must contain both classes 0 and 1.")
    return splits


def _conv2x2_avg_pool(norm_img, kernel):
    # 2x2 valid convolution over 4x4 grid -> 3x3 feature map -> ReLU -> global average pool
    acts = []
    for r in range(IMAGE_HEIGHT - 1):
        for c in range(IMAGE_WIDTH - 1):
            patch_sum = (
                norm_img[r][c] * kernel[0][0]
                + norm_img[r][c + 1] * kernel[0][1]
                + norm_img[r + 1][c] * kernel[1][0]
                + norm_img[r + 1][c + 1] * kernel[1][1]
            )
            acts.append(max(0.0, patch_sum))
    return sum(acts) / len(acts)


def _foreground_bbox(norm_img):
    fg_coords = [
        (r, c)
        for r in range(IMAGE_HEIGHT)
        for c in range(IMAGE_WIDTH)
        if norm_img[r][c] > 0.5
    ]
    if not fg_coords:
        return [0.0, 0.0, 0.0, 0.0]
    rows = [pt[0] for pt in fg_coords]
    cols = [pt[1] for pt in fg_coords]
    scale_h = float(IMAGE_HEIGHT - 1)
    scale_w = float(IMAGE_WIDTH - 1)
    return [
        min(cols) / scale_w,
        min(rows) / scale_h,
        max(cols) / scale_w,
        max(rows) / scale_h,
    ]


def fit_pipeline(train_records, seed=SEED):
    if not train_records:
        raise ValueError("train_records cannot be empty.")

    # Diagonal-sensitive 2x2 kernel
    kernel = [[1.0, -0.5], [-0.5, 1.0]]
    pos_feats = []
    neg_feats = []
    fg_boxes = []

    for rec in train_records:
        norm = validate_image_pixels(rec["pixels"])
        feat = _conv2x2_avg_pool(norm, kernel)
        if rec["label"] == 1:
            pos_feats.append(feat)
            fg_boxes.append(_foreground_bbox(norm))
        else:
            neg_feats.append(feat)

    if not pos_feats or not neg_feats:
        raise ValueError("Training records must include both positive and negative images.")

    pos_mean = sum(pos_feats) / len(pos_feats)
    neg_mean = sum(neg_feats) / len(neg_feats)
    midpoint = 0.5 * (pos_mean + neg_mean)
    weight = 12.0
    bias = -weight * midpoint

    avg_fg_box = [
        sum(box[i] for box in fg_boxes) / len(fg_boxes) for i in range(4)
    ]

    artifact = {
        "artifact_version": ARTIFACT_VERSION,
        "seed": seed,
        "input_schema": {
            "required_inference_fields": ["record_id", "pixels"],
            "height": IMAGE_HEIGHT,
            "width": IMAGE_WIDTH,
            "pixel_min": PIXEL_MIN,
            "pixel_max": PIXEL_MAX,
        },
        "parameters": {
            "conv_kernel_2x2": kernel,
            "cls_weight": weight,
            "cls_bias": bias,
            "bbox_bg": [0.0, 0.0, 0.0, 0.0],
            "bbox_fg": avg_fg_box,
        },
    }
    validate_artifact(artifact)
    return artifact


def validate_artifact(artifact):
    if not isinstance(artifact, dict):
        raise ValueError("Pipeline artifact must be a JSON object.")
    required_top = {"artifact_version", "seed", "input_schema", "parameters"}
    unknown = set(artifact.keys()) - required_top
    missing = required_top - set(artifact.keys())
    if unknown or missing:
        raise ValueError(f"Artifact schema mismatch (missing={missing}, unknown={unknown}).")

    if artifact["artifact_version"] != ARTIFACT_VERSION:
        raise ValueError(
            f"Unsupported artifact_version {artifact['artifact_version']!r}; expected {ARTIFACT_VERSION!r}."
        )

    schema = artifact["input_schema"]
    if schema.get("height") != IMAGE_HEIGHT or schema.get("width") != IMAGE_WIDTH:
        raise ValueError("Artifact image dimensions do not match 4x4 contract.")

    params = artifact["parameters"]
    for key in ("conv_kernel_2x2", "cls_weight", "cls_bias", "bbox_bg", "bbox_fg"):
        if key not in params:
            raise ValueError(f"Missing model parameter: {key}")
    if len(params["bbox_bg"]) != 4 or len(params["bbox_fg"]) != 4:
        raise ValueError("Localization bounding boxes must have 4 coordinates.")


def save_pipeline(artifact, json_path):
    validate_artifact(artifact)
    path = _check_safe_json_path(json_path)
    path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    return path


def load_pipeline(json_path):
    path = _check_safe_json_path(json_path)
    raw_bytes = path.read_bytes()
    # Guard against disguised binary pickle payloads even if renamed to .json
    if raw_bytes.startswith(b"\x80"):
        raise ValueError("Refusing binary pickle header in pipeline file.")
    artifact = json.loads(raw_bytes.decode("utf-8"))
    validate_artifact(artifact)
    return artifact


def predict(artifact, inference_records):
    validate_artifact(artifact)
    if not isinstance(inference_records, list) or not inference_records:
        raise ValueError("inference_records must be a non-empty list.")

    params = artifact["parameters"]
    kernel = params["conv_kernel_2x2"]
    w = float(params["cls_weight"])
    b = float(params["cls_bias"])
    bbox_bg = params["bbox_bg"]
    bbox_fg = params["bbox_fg"]

    results = []
    seen = set()
    for item in inference_records:
        if not isinstance(item, dict):
            raise ValueError("Each inference record must be a dict.")
        if "record_id" not in item or "pixels" not in item:
            raise ValueError("Inference record requires 'record_id' and 'pixels'.")
        rec_id = item["record_id"]
        if not isinstance(rec_id, str) or not rec_id.strip():
            raise ValueError("record_id must be a non-empty string.")
        if rec_id in seen:
            raise ValueError(f"Duplicate record_id in inference batch: {rec_id}")
        seen.add(rec_id)

        norm_img = validate_image_pixels(item["pixels"])
        feat = _conv2x2_avg_pool(norm_img, kernel)
        logit = w * feat + b
        prob = 1.0 / (1.0 + math.exp(-logit))
        pred_cls = 1 if prob >= 0.5 else 0
        bbox = [
            round((1.0 - prob) * bbox_bg[i] + prob * bbox_fg[i], 6)
            for i in range(4)
        ]
        results.append(
            {
                "record_id": rec_id,
                "class_prob": round(prob, 6),
                "predicted_label": pred_cls,
                "bbox": bbox,
            }
        )
    return results


def predictions_agree(before, after, tol=TOLERANCE):
    if len(before) != len(after):
        return False
    for a, b in zip(before, after):
        if a["record_id"] != b["record_id"] or a["predicted_label"] != b["predicted_label"]:
            return False
        if abs(a["class_prob"] - b["class_prob"]) > tol:
            return False
        for c1, c2 in zip(a["bbox"], b["bbox"]):
            if abs(c1 - c2) > tol:
                return False
    return True


def run_saved_pipeline_demo(fixture_path=FIXTURE_PATH, seed=SEED):
    import tempfile

    records = load_fixture(fixture_path)
    splits = split_fixture(records)
    artifact = fit_pipeline(splits["train"], seed=seed)

    # Inference inputs omit labels and group_ids to confirm zero training-data dependency.
    test_inputs = [
        {"record_id": r["record_id"], "pixels": r["pixels"]} for r in splits["test"]
    ]
    preds_before = predict(artifact, test_inputs)

    with tempfile.TemporaryDirectory() as tmpdir:
        model_file = Path(tmpdir) / "cnn_loc_pipeline.json"
        save_pipeline(artifact, model_file)
        reloaded = load_pipeline(model_file)
        preds_after = predict(reloaded, test_inputs)

    return {
        "data_source": "synthetic_4x4_grayscale_fixture_only",
        "disclaimer": (
            "Synthetic 6-image 4x4 grayscale fixture for saved-pipeline verification only; "
            "not a real vision dataset or evidence of real-world performance."
        ),
        "tolerance": TOLERANCE,
        "before_save_test_predictions": preds_before,
        "after_reload_test_predictions": preds_after,
        "within_tolerance": predictions_agree(preds_before, preds_after, tol=TOLERANCE),
    }


if __name__ == "__main__":
    print(json.dumps(run_saved_pipeline_demo(), indent=2))
