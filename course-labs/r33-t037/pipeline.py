"""Reproducible sequence configuration and tiny CPU LSTM cell check (Chapter 15)."""

import copy
import csv
import datetime as dt
import json
import math
import platform
import random
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
FIXTURE_PATH = LAB_DIR / "fixture.csv"
DEFAULT_CONFIG_PATH = LAB_DIR / "config.json"

SUPPORTED_SCHEMA_VERSION = "1.0"
ALLOWED_TOP_KEYS = {
    "schema_version",
    "seed",
    "is_synthetic_fixture",
    "feature_ordering",
    "split_ids",
    "algorithm_settings",
    "environment",
}
ALLOWED_SPLIT_KEYS = {"train", "val", "test"}
ALLOWED_ALGO_KEYS = {
    "cell_type",
    "window_size",
    "hidden_units",
    "forget_bias",
    "shuffle",
}
REQUIRED_CSV_COLUMNS = ("record_id", "timestamp", "value")


def runtime_environment():
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "dependencies": "stdlib-only",
    }


def build_default_config(seed=42):
    cfg = {
        "schema_version": SUPPORTED_SCHEMA_VERSION,
        "seed": seed,
        "is_synthetic_fixture": True,
        "feature_ordering": ["lag_2", "lag_1"],
        "split_ids": {
            "train": ["d1", "d2", "d3", "d4", "d5", "d6"],
            "val": ["d7", "d8"],
            "test": ["d9", "d10"],
        },
        "algorithm_settings": {
            "cell_type": "scalar_lstm_cell",
            "window_size": 2,
            "hidden_units": 1,
            "forget_bias": 1.0,
            "shuffle": False,
        },
        "environment": runtime_environment(),
    }
    validate_config(cfg)
    return cfg


def load_fixture(csv_path=FIXTURE_PATH):
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Fixture CSV has no header.")
        missing = [c for c in REQUIRED_CSV_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing CSV columns: {missing}")

        rows = []
        seen_ids = set()
        prev_date = None
        for raw in reader:
            rec_id = (raw.get("record_id") or "").strip()
            ts_str = (raw.get("timestamp") or "").strip()
            if not rec_id or not ts_str:
                raise ValueError("record_id and timestamp cannot be blank.")
            if rec_id in seen_ids:
                raise ValueError(f"Duplicate record_id: {rec_id}")
            seen_ids.add(rec_id)

            obs_date = dt.date.fromisoformat(ts_str)
            if prev_date is not None and obs_date != prev_date + dt.timedelta(days=1):
                raise ValueError(
                    f"Non-consecutive daily timestamp at {rec_id}: {ts_str}"
                )
            prev_date = obs_date

            val = float(raw["value"])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite observation at {rec_id}")

            rows.append(
                {
                    "record_id": rec_id,
                    "timestamp": ts_str,
                    "value": val,
                }
            )

    if not rows:
        raise ValueError("Fixture contains no observations.")
    return rows


def validate_config(cfg, fixture_rows=None):
    if not isinstance(cfg, dict):
        raise ValueError("Configuration must be a JSON object / dict.")

    unknown_top = set(cfg.keys()) - ALLOWED_TOP_KEYS
    if unknown_top:
        raise ValueError(f"Unknown top-level config field(s): {sorted(unknown_top)}")
    missing_top = ALLOWED_TOP_KEYS - set(cfg.keys())
    if missing_top:
        raise ValueError(f"Missing required config field(s): {sorted(missing_top)}")

    if cfg["schema_version"] != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {cfg['schema_version']}")
    if not isinstance(cfg["seed"], int) or isinstance(cfg["seed"], bool):
        raise ValueError("seed must be an integer.")
    if cfg["is_synthetic_fixture"] is not True:
        raise ValueError("is_synthetic_fixture must be True for this fixture.")

    algo = cfg["algorithm_settings"]
    if not isinstance(algo, dict):
        raise ValueError("algorithm_settings must be a dict.")
    unknown_algo = set(algo.keys()) - ALLOWED_ALGO_KEYS
    if unknown_algo:
        raise ValueError(f"Unknown algorithm setting(s): {sorted(unknown_algo)}")
    missing_algo = ALLOWED_ALGO_KEYS - set(algo.keys())
    if missing_algo:
        raise ValueError(f"Missing algorithm setting(s): {sorted(missing_algo)}")

    if algo["cell_type"] != "scalar_lstm_cell":
        raise ValueError(f"Unsupported cell_type: {algo['cell_type']}")
    if not isinstance(algo["shuffle"], bool):
        raise ValueError("shuffle must be a boolean.")
    if algo["shuffle"]:
        raise ValueError("Contradictory setting: shuffle=True is invalid for time series.")

    win = algo["window_size"]
    units = algo["hidden_units"]
    if not isinstance(win, int) or isinstance(win, bool) or win < 1:
        raise ValueError("window_size must be a positive integer.")
    if not isinstance(units, int) or isinstance(units, bool) or units != 1:
        raise ValueError("hidden_units must be 1 for scalar_lstm_cell.")
    if not math.isfinite(float(algo["forget_bias"])):
        raise ValueError("forget_bias must be finite.")

    feat_order = cfg["feature_ordering"]
    if not isinstance(feat_order, list) or len(feat_order) != win:
        raise ValueError(
            "Contradictory setting: feature_ordering length must match window_size."
        )
    expected_lags = [f"lag_{k}" for k in range(win, 0, -1)]
    if feat_order != expected_lags:
        raise ValueError(
            f"feature_ordering must list chronological lags {expected_lags}, got {feat_order}"
        )

    splits = cfg["split_ids"]
    if not isinstance(splits, dict) or set(splits.keys()) != ALLOWED_SPLIT_KEYS:
        raise ValueError("split_ids must define exactly train, val, and test.")
    for name in ("train", "val", "test"):
        if not isinstance(splits[name], list) or len(splits[name]) == 0:
            raise ValueError(f"split_ids['{name}'] must be a non-empty list.")
    if len(splits["train"]) <= win:
        raise ValueError("train split must be longer than window_size.")

    ordered_split_ids = splits["train"] + splits["val"] + splits["test"]
    if len(set(ordered_split_ids)) != len(ordered_split_ids):
        raise ValueError("Duplicate record IDs across train/val/test splits.")

    env = cfg["environment"]
    if not isinstance(env, dict) or not env.get("python_version"):
        raise ValueError("environment must record python_version.")

    if fixture_rows is not None:
        fixture_ids = [r["record_id"] for r in fixture_rows]
        if ordered_split_ids != fixture_ids:
            raise ValueError(
                "split_ids must partition the chronological fixture IDs without shuffling."
            )


def save_config(cfg, path):
    validate_config(cfg)
    out_cfg = copy.deepcopy(cfg)
    out_cfg["environment"] = runtime_environment()
    Path(path).write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    return out_cfg


def load_config(path=DEFAULT_CONFIG_PATH, fixture_rows=None):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(raw, fixture_rows=fixture_rows)
    return raw


def _sigmoid(x):
    x = max(min(x, 30.0), -30.0)
    return 1.0 / (1.0 + math.exp(-x))


def _lstm_forward_window(window, params):
    h = 0.0
    c = 0.0
    mean = params["train_mean"]
    std = params["train_std"]
    for raw_x in window:
        x = (raw_x - mean) / std
        f = _sigmoid(params["wf"] * x + params["uf"] * h + params["forget_bias"])
        i = _sigmoid(params["wi"] * x + params["ui"] * h + params["bi"])
        g = math.tanh(params["wg"] * x + params["ug"] * h + params["bg"])
        o = _sigmoid(params["wo"] * x + params["uo"] * h + params["bo"])
        c = f * c + i * g
        h = o * math.tanh(c)
    return h


def fit_sequence_model(train_rows, cfg):
    validate_config(cfg)
    win = cfg["algorithm_settings"]["window_size"]
    vals = [r["value"] for r in train_rows]
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    std = math.sqrt(var) if var > 0 else 1.0

    rng = random.Random(cfg["seed"])
    params = {
        "wf": rng.uniform(0.3, 0.8),
        "uf": rng.uniform(-0.3, 0.3),
        "forget_bias": float(cfg["algorithm_settings"]["forget_bias"]),
        "wi": rng.uniform(0.4, 0.9),
        "ui": rng.uniform(-0.3, 0.3),
        "bi": 0.0,
        "wg": rng.uniform(0.5, 1.0),
        "ug": rng.uniform(-0.2, 0.2),
        "bg": 0.0,
        "wo": rng.uniform(0.4, 0.9),
        "uo": rng.uniform(-0.2, 0.2),
        "bo": 0.2,
        "train_mean": mean,
        "train_std": std,
        "window_size": win,
    }

    # Fit linear readout y_hat = a * h + b on training windows only via closed-form OLS.
    hs = []
    targets = []
    for idx in range(win, len(vals)):
        hs.append(_lstm_forward_window(vals[idx - win : idx], params))
        targets.append(vals[idx])

    h_mean = sum(hs) / len(hs)
    y_mean = sum(targets) / len(targets)
    denom = sum((h - h_mean) ** 2 for h in hs)
    slope = sum((h - h_mean) * (y - y_mean) for h, y in zip(hs, targets)) / (denom or 1e-8)
    intercept = y_mean - slope * h_mean
    params["readout_slope"] = slope
    params["readout_intercept"] = intercept
    return params


def predict_windows(params, windows):
    if not isinstance(windows, list) or len(windows) == 0:
        raise ValueError("windows must be a non-empty 2D list of shape (batch, window_size).")

    win = params["window_size"]
    preds = []
    for row in windows:
        if not isinstance(row, (list, tuple)) or len(row) != win:
            raise ValueError(
                f"Incompatible input shape: expected window length {win}, got {row!r}"
            )
        clean_window = []
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"Window contains invalid numeric entry: {v!r}")
            clean_window.append(float(v))
        h = _lstm_forward_window(clean_window, params)
        preds.append(params["readout_slope"] * h + params["readout_intercept"])
    return preds


def run_configured_pipeline(cfg=None, csv_path=FIXTURE_PATH):
    rows = load_fixture(csv_path)
    active_cfg = copy.deepcopy(cfg) if cfg is not None else load_config(DEFAULT_CONFIG_PATH, fixture_rows=rows)
    validate_config(active_cfg, fixture_rows=rows)
    active_cfg["environment"] = runtime_environment()

    by_id = {r["record_id"]: r for r in rows}
    splits = {
        name: [by_id[rid] for rid in active_cfg["split_ids"][name]]
        for name in ("train", "val", "test")
    }

    params = fit_sequence_model(splits["train"], active_cfg)
    win = active_cfg["algorithm_settings"]["window_size"]
    all_ids = [r["record_id"] for r in rows]
    all_vals = [r["value"] for r in rows]
    idx_by_id = {rid: idx for idx, rid in enumerate(all_ids)}

    eval_outputs = {}
    for split_name in ("train", "val", "test"):
        split_ids = active_cfg["split_ids"][split_name]
        eval_ids = split_ids[win:] if split_name == "train" else split_ids
        windows = []
        actuals = []
        for rid in eval_ids:
            pos = idx_by_id[rid]
            windows.append(all_vals[pos - win : pos])
            actuals.append(all_vals[pos])
        preds = [round(p, 6) for p in predict_windows(params, windows)]
        mae = round(sum(abs(a - p) for a, p in zip(actuals, preds)) / len(actuals), 6)
        eval_outputs[split_name] = {
            "split_record_ids": split_ids,
            "target_record_ids": eval_ids,
            "windows": windows,
            "actual": actuals,
            "predicted": preds,
            "mae": mae,
        }

    return {
        "data_source": "synthetic_daily_fixture_only",
        "disclaimer": (
            "Synthetic 10-day series for configuration reproducibility checks only; "
            "not a real dataset or evidence of forecasting quality."
        ),
        "config": active_cfg,
        "splits": eval_outputs,
    }


if __name__ == "__main__":
    print(json.dumps(run_configured_pipeline(), indent=2))
