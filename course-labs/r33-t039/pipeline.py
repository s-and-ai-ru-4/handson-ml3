"""Text interface perturbation and OOV fallback check (Chapter 16 seq2seq)."""

import csv
import math
from pathlib import Path

SEED = 42
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1
MAX_SEQ_LEN = 4

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"
REQUIRED_FIELDS = ("record_id", "text", "label")

SPLIT_IDS = {
    "train": ("t1", "t3"),
    "val": ("t2", "t4"),
    "test": ("t5", "t6"),
}


def load_fixture(csv_path=FIXTURE_PATH):
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Fixture CSV is empty.")
        missing = [f for f in REQUIRED_FIELDS if f not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing CSV columns: {missing}")

        rows = []
        seen = set()
        for raw in reader:
            row = validate_record(raw, require_label=True)
            if row["record_id"] in seen:
                raise ValueError(f"Duplicate record_id: {row['record_id']}")
            seen.add(row["record_id"])
            rows.append(row)

    if not rows:
        raise ValueError("Fixture has no rows.")
    return rows


def validate_record(raw, require_label=False):
    if not isinstance(raw, dict):
        raise ValueError("Input record must be a dict.")
    if "record_id" not in raw or "text" not in raw:
        raise ValueError("Record must include 'record_id' and 'text' fields.")

    rec_id = raw["record_id"]
    text = raw["text"]
    if not isinstance(rec_id, str) or not rec_id.strip():
        raise ValueError("record_id must be a non-empty string.")
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Record {rec_id!r} has missing or blank text.")

    out = {
        "record_id": rec_id.strip(),
        "text": text.strip(),
    }
    if require_label or "label" in raw:
        try:
            lbl = int(raw["label"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid label in {rec_id!r}") from exc
        if lbl not in (0, 1):
            raise ValueError(f"Label in {rec_id!r} must be 0 or 1, got {lbl}")
        out["label"] = lbl
    return out


def split_fixture(rows, split_ids=SPLIT_IDS):
    by_id = {r["record_id"]: r for r in rows}
    seen = set()
    splits = {}
    for split_name in ("train", "val", "test"):
        ids = split_ids[split_name]
        subset = []
        for rid in ids:
            if rid in seen:
                raise ValueError(f"Record {rid} assigned to more than one split.")
            if rid not in by_id:
                raise ValueError(f"Unknown record_id in split: {rid}")
            seen.add(rid)
            subset.append(by_id[rid])
        if {r["label"] for r in subset} != {0, 1}:
            raise ValueError(f"Split '{split_name}' must contain both classes.")
        splits[split_name] = subset
    return splits


def tokenize_ordered(text):
    # Preserve left-to-right token order; never randomize within a sequence.
    return [tok for tok in text.lower().split() if tok]


def fit_encoder_decoder_scorer(train_rows, max_seq_len=MAX_SEQ_LEN, seed=SEED):
    if not train_rows:
        raise ValueError("train_rows cannot be empty.")

    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    pos_counts = {}
    neg_counts = {}

    for raw in train_rows:
        row = validate_record(raw, require_label=True)
        tokens = tokenize_ordered(row["text"])
        if len(tokens) > max_seq_len:
            raise ValueError(f"Training record {row['record_id']} exceeds max_seq_len={max_seq_len}")
        for tok in tokens:
            if tok not in vocab:
                vocab[tok] = len(vocab)
            if row["label"] == 1:
                pos_counts[tok] = pos_counts.get(tok, 0) + 1
            else:
                neg_counts[tok] = neg_counts.get(tok, 0) + 1

    # Assign token log-odds weights for encoder summary; <pad> and <unk> stay neutral (0.0).
    token_weights = {PAD_ID: 0.0, UNK_ID: 0.0}
    for tok, tid in vocab.items():
        if tid in (PAD_ID, UNK_ID):
            continue
        p_pos = pos_counts.get(tok, 0) + 0.5
        p_neg = neg_counts.get(tok, 0) + 0.5
        token_weights[tid] = math.log(p_pos / p_neg)

    return {
        "seed": seed,
        "max_seq_len": max_seq_len,
        "vocab": vocab,
        "token_weights": token_weights,
    }


def encode_sequence(model, text):
    tokens = tokenize_ordered(text)
    max_len = model["max_seq_len"]
    if len(tokens) > max_len:
        raise ValueError(
            f"Sequence length {len(tokens)} exceeds max_seq_len={max_len}."
        )
    vocab = model["vocab"]
    ids = [vocab.get(tok, UNK_ID) for tok in tokens]
    unk_count = sum(1 for tid in ids if tid == UNK_ID)
    padded_ids = ids + [PAD_ID] * (max_len - len(ids))
    return padded_ids, len(tokens), unk_count


def predict_records(model, records):
    if not isinstance(records, list) or len(records) == 0:
        raise ValueError("records must be a non-empty list of record dicts.")

    seen_ids = set()
    outputs = []
    weights = model["token_weights"]

    for raw in records:
        row = validate_record(raw, require_label=False)
        if row["record_id"] in seen_ids:
            raise ValueError(f"Duplicate record_id in batch: {row['record_id']}")
        seen_ids.add(row["record_id"])

        token_ids, length, unk_count = encode_sequence(model, row["text"])
        # Stateless per-record recurrent accumulation in left-to-right token order
        state = 0.0
        for pos in range(length):
            tid = token_ids[pos]
            state = 0.85 * state + weights[tid]

        prob_pos = 1.0 / (1.0 + math.exp(-state))
        all_oov = unk_count == length
        pred_label = 0 if all_oov else (1 if prob_pos >= 0.5 else 0)

        outputs.append(
            {
                "record_id": row["record_id"],
                "token_ids": token_ids,
                "unk_count": unk_count,
                "used_unk_fallback": unk_count > 0,
                "all_oov_fallback": all_oov,
                "score_pos": round(prob_pos, 6),
                "predicted_label": pred_label,
            }
        )
    return outputs


def align_by_record_id(prediction_rows):
    return {row["record_id"]: row for row in prediction_rows}


def run_perturbation_check(csv_path=FIXTURE_PATH, seed=SEED):
    rows = load_fixture(csv_path)
    splits = split_fixture(rows)
    model = fit_encoder_decoder_scorer(splits["train"], seed=seed)

    val_out = predict_records(model, splits["val"])
    test_forward = predict_records(model, splits["test"])
    test_reversed = predict_records(model, list(reversed(splits["test"])))

    aligned_forward = align_by_record_id(test_forward)
    aligned_reversed = align_by_record_id(test_reversed)

    oov_probe = predict_records(
        model,
        [{"record_id": "probe_oov", "text": "purple planet"}],
    )[0]

    return {
        "data_source": "synthetic_text_fixture_only",
        "disclaimer": (
            "Fictional 6-record fixture for interface perturbation checks only; "
            "not a real corpus, not evidence of NMT quality, and not a claim of broad adversarial robustness."
        ),
        "vocab": model["vocab"],
        "val_predictions": val_out,
        "test_forward": test_forward,
        "test_reversed_batch": test_reversed,
        "order_invariant_after_id_alignment": aligned_forward == aligned_reversed,
        "all_oov_probe": oov_probe,
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_perturbation_check(), indent=2))
