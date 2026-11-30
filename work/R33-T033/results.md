# Verification Record: R33-T033

> Synthetic three-state chain results verify RL contract and baseline comparison only, not CartPole or real-world performance.

## Tool Versions

- Python: `3.9.6` (standard library only; no third-party packages required)
- OS: `macOS-27.2.1-arm64-arm-64bit`

## Expected vs Actual Summary

| Check | Expected | Actual |
| :--- | :--- | :--- |
| `[right, right]` reward (`ep_right`) | `1.0` | `1.0` |
| 5× `left` reward & step cap (`ep_left_cap`) | `0.0` / `hit_step_cap=True` | `0.0` / `hit_step_cap=True` |
| `AlwaysRightBaseline` (`is_naive_baseline=True`) | `right`, reward `1.0` | `right`, reward `1.0` |
| `LinearNNPolicy` rollout | `['right', 'right']`, reward `1.0` | `['right', 'right']`, reward `1.0` |

## Unit Test Run

Command: `python3 -m unittest discover -s course-labs/r33-t033 -p "test_*.py" -v`

```text
test_baseline_uses_training_data_only_and_compares_honestly (test_pipeline.TestThreeStateChainBaseline) ... ok
test_chain_dynamics_right_right_and_five_left_actions (test_pipeline.TestThreeStateChainBaseline) ... ok
test_fixture_episodes_and_disjoint_splits (test_pipeline.TestThreeStateChainBaseline) ... ok
test_split_leakage_is_rejected (test_pipeline.TestThreeStateChainBaseline) ... ok
test_unfitted_policy_rejected_and_bad_action_rejected (test_pipeline.TestThreeStateChainBaseline) ... ok

----------------------------------------------------------------------
Ran 5 tests in 0.000s

OK
```
