# R33-T040: Saved-Pipeline Vision Interface (Chapter 14)

This directory adds a small JSON saved-pipeline interface beside the "Classification and Localization" section of [`14_deep_computer_vision_with_cnns.ipynb`](../../14_deep_computer_vision_with_cnns.ipynb). It fits a 2x2 convolutional feature and bounding-box head on `4x4` grayscale images, exports parameters to JSON, reloads them without training data, and validates inputs at inference time.

> **Scope note:** `fixture.json` contains 6 synthetic `4x4` grayscale arrays built strictly for verifying serialization and schema validation. It is not Oxford-IIIT Pets, ImageNet, or clinical imaging data, and results on this fixture are not evidence of real-world vision performance.

## Fixture Contract (`fixture.json`) and Split Design

Schema: `(record_id, group_id, pixels, label)` stored as JSON (`is_synthetic_fixture: true`):

- `img_1` (`g_train`), `img_2` (`g_val`), `img_3` (`g_test`): `4x4` all-zero (`0`) grayscale images with `label = 0`.
- `img_4` (`g_train`), `img_5` (`g_val`), `img_6` (`g_test`): `4x4` grayscale images with a white main diagonal (`255`) and `label = 1`.

Groups `g_train`, `g_val`, and `g_test` keep `train` (`img_1, img_4`), `val` (`img_2, img_5`), and `test` (`img_3, img_6`) disjoint and balanced.

## Serialization Contract, Results, and Limits

- **Safe JSON persistence:** `save_pipeline` and `load_pipeline` serialize `artifact_version` (`"1.0"`), `seed` (`42`), `input_schema` (`4x4` pixels in `[0, 255]`), and model `parameters` (`conv_kernel_2x2`, `cls_weight`, `cls_bias`, `bbox_bg`, `bbox_fg`). Pickle files (`.pkl`, `.pickle`) and disguised pickle binary headers (`0x80`) are explicitly rejected.
- **Inference contract (`predict`):** Requires only `record_id` and `4x4` `pixels` (no labels, group IDs, training data, or credentials). Before-save and after-reload test outputs agree within `TOLERANCE = 1e-9`:
  - `img_3` -> `class_prob = 0.017986`, `predicted_label = 0`, `bbox = [0.0, 0.0, 0.017986, 0.017986]`
  - `img_6` -> `class_prob = 0.982014`, `predicted_label = 1`, `bbox = [0.0, 0.0, 0.982014, 0.982014]`
- **Limits and real-data extensions:** A single fixed-size `4x4` grayscale filter and prototype bounding-box head only verify saved-model plumbing; real localization requires multi-scale spatial backbones and IoU evaluation. Any optional real-image extension must separately document its dataset source, license, access rules, and leak-free split design.

## Prerequisites & Running Checks

- Python 3.10+ in a virtual environment (standard library only; no external frameworks, credentials, or GPU needed).

Run from the repository root:

```bash
python3 -m unittest discover -s course-labs/r33-t040 -p "test_*.py"
```
