# Verification Record: R33-T039

Note: Outputs below come from the 6-record fictional text fixture (`course-labs/r33-t039/fixture.csv`) and verify interface perturbation handling only, not real-world NLP performance or broad adversarial robustness.

## Tool Versions

- Python: `3.15.2` (venv, standard library only)
- OS: `macOS-27.2.1-arm64-arm-64bit-Mach-O`

## Expected vs Actual

| Check | Expected | Actual |
| :--- | :--- | :--- |
| Reversed batch matches forward batch after ID alignment | `True` | `True` |
| `t5` (`"red fruit"`) score & label | `[0.71785, 1]` | `[0.71785, 1]` |
| `t6` (`"blue cloud"`) score & label | `[0.28215, 0]` | `[0.28215, 0]` |
| All-OOV probe (`"purple planet"`) fallback | `token_ids=[1,1,0,0], score=0.5, label=0` | `token_ids=[1, 1, 0, 0], score=0.5, label=0` |

## Unit Test Run

Command: `python3 -m unittest discover -s course-labs/r33-t039 -p "test_*.py" -v`

```text
test_fixture_contract_and_splits (test_pipeline.TestTextInputPerturbations.test_fixture_contract_and_splits) ... ok
test_record_order_permutation_preserves_aligned_results (test_pipeline.TestTextInputPerturbations.test_record_order_permutation_preserves_aligned_results) ... ok
test_rejects_missing_fields_and_length_overflow (test_pipeline.TestTextInputPerturbations.test_rejects_missing_fields_and_length_overflow) ... ok
test_unseen_tokens_map_to_explicit_unk_fallback (test_pipeline.TestTextInputPerturbations.test_unseen_tokens_map_to_explicit_unk_fallback) ... ok

----------------------------------------------------------------------
Ran 4 tests in 0.000s

OK
```

## Deliberate Mismatch Check

Altering expected `t5` score `0.71785` to `0.12345` in a scratch copy failed with exit code `1`:

```text
.F..
======================================================================
FAIL: test_record_order_permutation_preserves_aligned_results (test_pipeline.TestTextInputPerturbations.test_record_order_permutation_preserves_aligned_results)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/tmp/neg_r33_t039/test_pipeline.py", line 37, in test_record_order_permutation_preserves_aligned_results
    self.assertEqual(forward_map["t5"]["score_pos"], 0.12345)
    ~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: 0.71785 != 0.12345

----------------------------------------------------------------------
Ran 4 tests in 0.001s

FAILED (failures=1)
```
