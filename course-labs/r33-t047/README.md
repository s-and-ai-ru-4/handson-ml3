# R33-T047: Chapter 11 Saved-Pipeline Interface (`Reusing Pretrained Layers`)

This scoped teaching component accompanies the **Reusing Pretrained Layers** section of [`11_training_deep_neural_networks.ipynb`](../../11_training_deep_neural_networks.ipynb). It trains a small CPU-only model with frozen feature-extractor weights and a fine-tuned binary head, saves and reloads the configuration/parameters strictly in **JSON** (rejecting untrusted pickle files), and exposes a schema-validated prediction function requiring no training data or credentials at inference time.

> **Scope & Synthetic Data Notice:** `fixture.json` contains six synthetic 4×4 grayscale images created strictly as a **CPU smoke fixture for pipeline verification**. It is **not** Fashion-MNIST or any real-world/clinical dataset, and passing checks must not be cited as evidence of real-world or clinical performance.

## Data Contract (`fixture.json`)

| Field | Type / Constraint | Description |
| :--- | :--- | :--- |
| `record_id` | unique non-empty `str` | `img_01`..`img_06` |
| `group_id` | non-empty `str` | `g1` (train), `g2` (val), `g3` (test) |
| `pixels` | `4×4` matrix of finite numbers in `[0, 255]` (excluding `bool`) | 3 all-zero images (`label=0`) and 3 white-diagonal `255` images (`label=1`) |
| `label` | `int` in `{0, 1}` | Binary class label |

### Explicit Train / Validation / Test Split Design

- `train` (`g1`): `img_01`, `img_04`
- `val` (`g2`): `img_02`, `img_05`
- `test` (`g3`): `img_03`, `img_06`

## Environment & Prerequisites

- **Python:** `3.9.6` (standard library only; offline, CPU-only, no TensorFlow/Keras or credentials required).

## Running the Check

```bash
python3 -m unittest discover -s course-labs/r33-t047 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- Uses a frozen 2-unit 4×4 feature projection plus a 2-weight logistic head trained on 2 synthetic images; intended strictly for saved-model contract verification.
- Any optional real-data extension must separately document its dataset source, licence, access requirements, and split design before training or evaluation.
