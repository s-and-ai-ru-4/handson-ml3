# R33-T044: Policy Gradients Evaluation Metric Verification

> Accompanies [`18_reinforcement_learning.ipynb`](../../18_reinforcement_learning.ipynb) (**Policy Gradients**).

## 1. Objective

Implement and independently cross-check evaluation metrics for a bounded reinforcement learning three-state chain fixture, explicitly defining averaging modes and zero-denominator behavior (including Policy Gradients reward normalization when standard deviation is zero).

## 2. Synthetic Three-State Chain & Contract (`fixture.json`)

- States: `0` (start), `1`, `2` (terminal with entry reward `1.0`).
- Actions: `right` advances `min(2, state + 1)`, `left` retreats `max(0, state - 1)` with floor `0`.
- Step cap: `max_steps = 5`.
  - `[right, right]` reaches terminal state `2` in 2 steps with total return `1.0`.
  - `["left", "left", "left", "left", "left"]` hits the 5-step cap at state `0` with total return `0.0`.
- Schema: `(episode_id, state, action, next_state, reward, terminated)`.
- Disjoint episode splits:
  - `train`: `ep_train_right`, `ep_train_left`, `ep_train_mixed`
  - `validation`: `ep_val_right`, `ep_val_left`
  - `test`: `ep_test_right`, `ep_test_left`

> **Synthetic Data Notice:** `fixture.json` is a simulated three-state chain fixture created strictly for metric and contract verification. It is **not** a CartPole/Atari benchmark and does not constitute evidence of real-world or clinical performance.

## 3. Metric Definitions, Averaging & Zero-Denominator Rules

1. **Episode-level (macro) averaging vs step-weighted averaging:**
   - `mean_episode_return`: unweighted mean of per-episode returns (`sum(returns) / episode_count`). On `test` (`[1.0, 0.0]`), `mean_episode_return = 0.5`.
   - `mean_discounted_return` (`gamma=0.9`): unweighted mean of `G_0` (`0.9` for `[right, right]`, `0.0` for `5x left`) -> `0.45`.
   - `terminal_success_rate`: fraction of episodes terminating at state `2` -> `0.5`.
   - `mean_step_reward`: step-weighted average (`total_reward_sum / total_steps`) -> `(1.0 + 0.0) / (2 + 5) = 1/7`.
2. **Independent cross-check:** `evaluate_rl_episodes` (backward dynamic programming) is verified against `independent_crosscheck_rl_metrics` (explicit forward `gamma ** t` summation) within `1e-12`, alongside Chapter 18's `discount_rewards([10, 0, -50], 0.8) == [-22.0, -40.0, -50.0]`.
3. **Zero-denominator behavior:**
   - `safe_divide(num, denom, zero_division=0.0|"raise")` returns `0.0` (or raises `ZeroDivisionError` when configured).
   - `discount_and_normalize_rewards(..., zero_std_policy="zero"|"raise")` avoids Chapter 18's divide-by-zero when all discounted rewards are equal (e.g. `5x left`).
4. **Canonical cross-check examples:**
   - Classification: `y_true=[1, 1, 0, 0]`, `y_pred=[1, 0, 1, 0]` -> `precision = recall = 0.5`.
   - Regression: `y_true=[1, 2, 3]`, `y_pred=[1, 3, 2]` -> `MAE = 2/3`.

## 4. Verification & Prerequisites

Run the automated check from the repository root:

```bash
python3 -m unittest discover -s course-labs/r33-t044 -p "test_*.py" -v
```

Runtime & prerequisites:
- Python `3.14.5` using the Python standard library only (`json`, `math`, `numbers`, `pathlib`, `typing`, `unittest`).
- No NumPy, TensorFlow, Gymnasium, GPU, or external dataset is required.

Verification evidence (`inputs.json`, `expected_results.json`, `actual_results.json`, `tool_versions.txt`, `test_runs.log`) is stored under `work/R33-T044/` for the organisation-fork PR (to be omitted from any later upstream PR).

## 5. Limits & Real-Data Extension Policy

Synthetic three-state chain metrics verify metric calculations only, not control performance in real environments. Any optional real-environment or real-data extension must separately document its source, licence, access requirements, and evaluation split design.
