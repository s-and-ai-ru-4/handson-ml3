# R33-T033: Chapter 18 Three-State Chain & Always-Right Baseline

This scoped teaching component accompanies the **Neural Network Policies** section of [`18_reinforcement_learning.ipynb`](../../18_reinforcement_learning.ipynb). It implements the bounded 3-state chain fixture, an `always_right` baseline (`AlwaysRightBaseline`, `is_naive_baseline=True`), and a 1-layer logistic policy (`LinearNNPolicy`) trained exclusively on training episodes.

> **Scope & Synthetic Data Notice:** `fixture.csv` defines synthetic 3-state chain trajectories (`start=0`, `right` advances by 1, `left` retreats with floor `0`, state `2` terminal with entry reward `1`, step cap `5`). Passing tests verify the RL contract and baseline comparison only—never CartPole or real-world control performance.

## Data Contract (`fixture.csv`)

Schema: `(episode_id, state, action, next_state, reward, terminated)`

| Split | `episode_id` | Action Sequence | Total Reward | Outcome |
| :--- | :--- | :--- | ---: | :--- |
| `train` | `ep_train_1` | `["right", "right"]` | `1.0` | Reaches terminal state `2` |
| `train` | `ep_train_2` | `["left"] * 5` | `0.0` | Hits step cap `5` |
| `val` | `ep_val_1` | `["left", "right", "right"]` | `1.0` | Reaches terminal state `2` |
| `test` | `ep_right` | `["right", "right"]` | `1.0` | Reaches terminal state `2` |
| `test` | `ep_left_cap` | `["left"] * 5` | `0.0` | Hits step cap `5` |

## Environment & Prerequisites

- **Python:** `3.9.6` (standard library only; no TensorFlow, Gym, or external service required).
- **Seed / Bounds:** `SEED = 42`, `STEP_CAP = 5`, CPU-only, offline.

## Running the Check

```bash
python3 -m unittest discover -s course-labs/r33-t033 -p "test_*.py" -v
```

## Limits & Optional Real-Data Extension

- This deterministic 3-state chain checks transition accounting, step truncation, and training-only baseline fitting; it does not train a deep policy on continuous control benchmarks.
- Any extension to a real environment or offline RL dataset must separately record its source, licence, access requirements, and episode/trajectory split design.
