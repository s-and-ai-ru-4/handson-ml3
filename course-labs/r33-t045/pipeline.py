"""R33-T045: Explicit float32 image preprocessing contract with channel axis.

Validates 4x4 grayscale image dimensions and [0, 255] pixel bounds, scales to
IEEE-754 float32 in [0.0, 1.0] with explicit shape (N, 4, 4, 1), enforces
training-only fit state, and rejects held-out split contamination.
"""

from array import array
from dataclasses import dataclass
import math
from numbers import Real
import struct
from typing import Any

EXPECTED_HEIGHT = 4
EXPECTED_WIDTH = 4
EXPECTED_CHANNELS = 1
PIXEL_SCALE_MAX = 255.0
VALID_LABELS = (0, 1)


def _to_float32(value: float) -> float:
    """Round a Python float to exact IEEE-754 single-precision float32."""
    return struct.unpack("!f", struct.pack("!f", float(value)))[0]


@dataclass(frozen=True)
class Float32ImageBatch:
    """Immutable preprocessed tensor batch with explicit float32 dtype and NHWC shape."""

    dtype: str
    shape: tuple[int, int, int, int]
    record_ids: tuple[str, ...]
    group_ids: tuple[str, ...]
    labels: tuple[int, ...]
    data: tuple[tuple[tuple[tuple[float, ...], ...], ...], ...]
    raw_bytes: bytes

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype,
            "shape": list(self.shape),
            "record_ids": list(self.record_ids),
            "group_ids": list(self.group_ids),
            "labels": list(self.labels),
            "byte_length": len(self.raw_bytes),
            "sample_tensors": [
                [[[float(ch) for ch in col] for col in row] for row in img]
                for img in self.data
            ],
        }


def validate_and_preprocess_image(record: Any) -> tuple[str, str, int, tuple[tuple[tuple[float, ...], ...], ...], list[float]]:
    """Validate one (record_id, group_id, pixels, label) record and return float32 HWC tensor."""
    if not isinstance(record, dict):
        raise ValueError("Each record must be a dictionary")

    for field in ("record_id", "group_id", "pixels", "label"):
        if field not in record:
            raise ValueError(f"Missing required field '{field}'")

    record_id = record["record_id"]
    group_id = record["group_id"]
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError("record_id must be a non-empty string")
    if not isinstance(group_id, str) or not group_id.strip():
        raise ValueError("group_id must be a non-empty string")

    label = record["label"]
    if isinstance(label, bool) or not isinstance(label, int) or label not in VALID_LABELS:
        raise ValueError(f"label must be integer 0 or 1, got {label!r}")

    pixels = record["pixels"]
    if not isinstance(pixels, (list, tuple)) or len(pixels) != EXPECTED_HEIGHT:
        raise ValueError(
            f"Invalid image height: expected {EXPECTED_HEIGHT} rows, "
            f"got {len(pixels) if isinstance(pixels, (list, tuple)) else type(pixels).__name__}"
        )

    tensor_rows: list[tuple[tuple[float, ...], ...]] = []
    flat_values: list[float] = []
    for row_idx, row in enumerate(pixels):
        if not isinstance(row, (list, tuple)) or len(row) != EXPECTED_WIDTH:
            raise ValueError(
                f"Invalid image width at row {row_idx}: expected {EXPECTED_WIDTH} columns, "
                f"got {len(row) if isinstance(row, (list, tuple)) else type(row).__name__}"
            )
        tensor_cols: list[tuple[float, ...]] = []
        for col_idx, px in enumerate(row):
            if isinstance(px, bool) or not isinstance(px, Real):
                raise ValueError(
                    f"Invalid pixel type at ({row_idx}, {col_idx}): expected scalar number, got {px!r}"
                )
            fval = float(px)
            if not math.isfinite(fval):
                raise ValueError(f"Non-finite pixel value at ({row_idx}, {col_idx}): {px!r}")
            if fval < 0.0 or fval > PIXEL_SCALE_MAX:
                raise ValueError(
                    f"Out-of-range pixel at ({row_idx}, {col_idx}): {px!r} not in [0, 255]"
                )
            scaled = _to_float32(fval / PIXEL_SCALE_MAX)
            tensor_cols.append((scaled,))
            flat_values.append(scaled)
        tensor_rows.append(tuple(tensor_cols))

    return record_id.strip(), group_id.strip(), label, tuple(tensor_rows), flat_values


def split_records_by_group(
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    split_groups: dict[str, list[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Validate records and split by strictly disjoint group_id assignments."""
    if not records:
        raise ValueError("records cannot be empty")

    required_splits = ("train", "validation", "test")
    if set(split_groups.keys()) != set(required_splits):
        raise ValueError("split_groups must declare train, validation, and test")

    group_to_split: dict[str, str] = {}
    for split_name in required_splits:
        groups = split_groups[split_name]
        if not groups:
            raise ValueError(f"{split_name} split must declare at least one group_id")
        for gid in groups:
            if gid in group_to_split:
                raise ValueError(f"Group leakage detected: '{gid}' in multiple splits")
            group_to_split[gid] = split_name

    seen_ids: set[str] = set()
    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in required_splits}
    for record in records:
        rid, gid, _, _, _ = validate_and_preprocess_image(record)
        if rid in seen_ids:
            raise ValueError(f"Duplicate record_id '{rid}'")
        seen_ids.add(rid)
        if gid not in group_to_split:
            raise ValueError(f"Undeclared group_id '{gid}' for record '{rid}'")
        splits[group_to_split[gid]].append(dict(record))

    for split_name in required_splits:
        if not splits[split_name]:
            raise ValueError(f"{split_name} split is empty")

    return splits


class ImagePreprocessingContract:
    """Explicit float32 (N, 4, 4, 1) preprocessor with read-only held-out transform."""

    def __init__(self) -> None:
        self._is_fitted: bool = False
        self._scale_divisor: float = PIXEL_SCALE_MAX
        self._train_record_ids: frozenset[str] = frozenset()
        self._train_group_ids: frozenset[str] = frozenset()
        self._train_pixel_range: tuple[float, float] | None = None

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def scale_divisor(self) -> float:
        return self._scale_divisor

    @property
    def train_record_ids(self) -> frozenset[str]:
        return self._train_record_ids

    @property
    def train_group_ids(self) -> frozenset[str]:
        return self._train_group_ids

    @property
    def train_pixel_range(self) -> tuple[float, float] | None:
        return self._train_pixel_range

    def _encode_batch(
        self,
        records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
        reject_train_contamination: bool,
    ) -> Float32ImageBatch:
        if not records:
            raise ValueError("Input records cannot be empty")

        seen_ids: set[str] = set()
        record_ids: list[str] = []
        group_ids: list[str] = []
        labels: list[int] = []
        tensors: list[tuple[tuple[tuple[float, ...], ...], ...]] = []
        flat_all: list[float] = []

        for record in records:
            rid, gid, label, tensor_hwc, flat_vals = validate_and_preprocess_image(record)
            if rid in seen_ids:
                raise ValueError(f"Duplicate record_id '{rid}' within batch")
            seen_ids.add(rid)

            if reject_train_contamination:
                if rid in self._train_record_ids:
                    raise ValueError(
                        f"Split contamination rejected: record_id '{rid}' belongs to training split"
                    )
                if gid in self._train_group_ids:
                    raise ValueError(
                        f"Split contamination rejected: group_id '{gid}' belongs to training split"
                    )

            record_ids.append(rid)
            group_ids.append(gid)
            labels.append(label)
            tensors.append(tensor_hwc)
            flat_all.extend(flat_vals)

        buf = array("f", flat_all)
        return Float32ImageBatch(
            dtype="float32",
            shape=(len(records), EXPECTED_HEIGHT, EXPECTED_WIDTH, EXPECTED_CHANNELS),
            record_ids=tuple(record_ids),
            group_ids=tuple(group_ids),
            labels=tuple(labels),
            data=tuple(tensors),
            raw_bytes=buf.tobytes(),
        )

    def fit(self, train_records: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> "ImagePreprocessingContract":
        """Validate training records and lock training-only split & scaling metadata."""
        batch = self._encode_batch(train_records, reject_train_contamination=False)
        flat_scaled = [
            ch
            for img in batch.data
            for row in img
            for col in row
            for ch in col
        ]
        self._train_record_ids = frozenset(batch.record_ids)
        self._train_group_ids = frozenset(batch.group_ids)
        self._train_pixel_range = (min(flat_scaled), max(flat_scaled))
        self._scale_divisor = PIXEL_SCALE_MAX
        self._is_fitted = True
        return self

    def fit_transform(self, train_records: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> Float32ImageBatch:
        """Fit on training data and return preprocessed float32 training batch."""
        self.fit(train_records)
        return self._encode_batch(train_records, reject_train_contamination=False)

    def transform(self, held_out_records: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> Float32ImageBatch:
        """Read-only transform for held-out splits; fitting is impossible and contamination is rejected."""
        if not self._is_fitted:
            raise RuntimeError("Contract must be fit on training records before calling transform")
        return self._encode_batch(held_out_records, reject_train_contamination=True)


def run_preprocessing_pipeline(
    records: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    split_groups: dict[str, list[str]],
) -> dict[str, Any]:
    """Split records cleanly, fit preprocessor on train only, and transform held-out splits."""
    splits = split_records_by_group(records, split_groups)
    contract = ImagePreprocessingContract()
    train_batch = contract.fit_transform(splits["train"])
    val_batch = contract.transform(splits["validation"])
    test_batch = contract.transform(splits["test"])
    return {
        "train": train_batch.to_summary_dict(),
        "validation": val_batch.to_summary_dict(),
        "test": test_batch.to_summary_dict(),
    }


if __name__ == "__main__":
    from fixture import RECORDS, SPLIT_GROUPS

    output = run_preprocessing_pipeline(RECORDS, SPLIT_GROUPS)
    for split_name, summary in output.items():
        print(
            f"{split_name}: ids={summary['record_ids']} "
            f"dtype={summary['dtype']} shape={summary['shape']} bytes={summary['byte_length']}"
        )
