# R33-T054: Bounded CPU smoke run

This component runs a deterministic, constant-naive baseline over at most 32 synthetic image records. It asserts interface shape and finite output only; it is pipeline verification, not evidence of useful accuracy or real-world/clinical performance.

The fixture contains six 4x4 images with IDs `s1`-`s6`, unique group IDs `sg1`-`sg6`, fixed train/validation/test IDs, three all-zero label-0 images, and three white-diagonal label-1 images.

The run uses seed 42, 1 update step, no GPU, credentials, downloads, or framework, and reports a finite loss and six predictions. Training behavior is intentionally not claimed as learned accuracy.

Run:

```bash
python3 -m unittest discover -s course-labs/r33-t054 -p "test_*.py"
```
