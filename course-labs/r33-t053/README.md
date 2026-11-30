# R33-T053: Metric verification

This CPU-only component independently checks two common metrics on small synthetic values. It is pipeline verification, not evidence of real-world or clinical performance.

Binary precision and recall are macro values for the positive class with true/false positive/negative denominators; if a denominator is zero, that metric is `0.0`. The required example is truth `[1,1,0,0]` and prediction `[1,0,1,0]`, yielding precision `0.5` and recall `0.5`. MAE averages absolute absolute errors: truth `[1,2,3]` versus prediction `[1,3,2]` is `2/3`.

The image fixture contains six synthetic 4x4 grayscale images, IDs `i1`-`i6`, unique group IDs `g1`-`g6`, three all-zero label-0 images, and three white-diagonal label-1 images. Fixed groups and a train/validation/test split are documented in `fixture.json`.

Run:

```bash
python3 -m unittest discover -s course-labs/r33-t053 -p "test_*.py"
```
