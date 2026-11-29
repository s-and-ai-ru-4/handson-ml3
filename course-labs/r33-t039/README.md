# R33-T039: Text Input Perturbation Check (Chapter 16 Seq2Seq)

This directory adds a bounded text-interface perturbation test beside the "An Encoder-Decoder Network for Neural Machine Translation" section of [`16_nlp_with_rnns_and_attention.ipynb`](../../16_nlp_with_rnns_and_attention.ipynb). It checks batch record-order invariance after ID alignment, explicit `<unk>` mapping for unseen tokens, and rejection of malformed inputs.

> **Scope note:** `fixture.csv` holds 6 fictional two-word phrases created solely to verify text pipeline interfaces. It is not a real translation or sentiment corpus, does not measure real-world or clinical NLP quality, and makes no claim of broad adversarial robustness.

## Fixture Contract (`fixture.csv`) and Split Layout

Schema: `(record_id, text, label)`

| record_id | text | label | Split |
| :--- | :--- | ---: | :--- |
| t1 | `red apple` | 1 | train |
| t2 | `green apple` | 1 | val |
| t3 | `blue sky` | 0 | train |
| t4 | `dark sky` | 0 | val |
| t5 | `red fruit` | 1 | test |
| t6 | `blue cloud` | 0 | test |

Vocabulary is fitted strictly on `train` (`t1, t3`), yielding `{"<pad>": 0, "<unk>": 1, "red": 2, "apple": 3, "blue": 4, "sky": 5}` with fixed padded sequence length `MAX_SEQ_LEN = 4`. Token order inside each phrase is kept strictly left-to-right.

## Stated Perturbations and Expected Results

1. **Valid modality perturbation (batch record-order permutation with stable IDs):** Evaluating `[t5, t6]` versus `[t6, t5]` resets recurrent state per record, so `align_by_record_id` produces identical outputs (`t5 -> token_ids [2, 1, 0, 0], score_pos=0.71785, label=1`; `t6 -> token_ids [4, 1, 0, 0], score_pos=0.28215, label=0`).
2. **Unseen token fallback:** Out-of-vocabulary words (`green`, `dark` in `val`; `fruit`, `cloud` in `test`) map to `UNK_ID = 1` with `used_unk_fallback = True`. An all-OOV phrase (`"purple planet"`) maps to `[1, 1, 0, 0]` with `all_oov_fallback = True`, neutral score `0.5`, and fallback label `0`.
3. **Unsupported inputs rejected:** Missing `text` fields, blank whitespace strings, duplicate batch IDs, and sequences longer than `MAX_SEQ_LEN = 4` raise `ValueError`.
4. **Limits and real-data extensions:** Checking batch-order invariance and `<unk>` indexing only guards against cross-sample state leakage and vocabulary crashes; it does not defend against paraphrases, typos, or adversarial text perturbations. Any optional real-corpus extension must separately document its data source, license, access rules, and split design.

## Prerequisites & Running Checks

- Python 3.10+ in a virtual environment (standard library only; no external libraries, credentials, or GPU needed).

Run from the repository root:

```bash
python3 -m unittest discover -s course-labs/r33-t039 -p "test_*.py"
```
