"""Three-state chain environment and always-right baseline (Chapter 18: Neural Network Policies)."""

from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

SEED = 42
STEP_CAP = 5
TERMINAL_STATE = 2
VALID_ACTIONS = ("left", "right")
FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.csv"
REQUIRED_COLUMNS = ("episode_id", "state", "action", "next_state", "reward", "terminated")

EPISODE_SPLITS: Dict[str, Tuple[str, ...]] = {
    "train": ("ep_train_1", "ep_train_2"),
    "val": ("ep_val_1",),
    "test": ("ep_right", "ep_left_cap"),
}


class ThreeStateChainEnv:
    """
    Bounded three-state chain:
    - Starts at state 0.
    - 'right' advances by 1 (capped at 2); 'left' retreats by 1 with a floor of 0.
    - State 2 is terminal with entry reward 1.0; all other transitions give 0.0.
    - Episodes stop at state 2 or after step_cap steps.
    """

    def __init__(self, step_cap: int = STEP_CAP) -> None:
        if step_cap <= 0:
            raise ValueError("step_cap must be positive.")
        self.step_cap = step_cap
        self.state = 0
        self.steps = 0
        self.terminated = False

    def reset(self) -> int:
        self.state = 0
        self.steps = 0
        self.terminated = False
        return self.state

    def step(self, action: str) -> Tuple[int, float, bool, bool]:
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action '{action}'; expected one of {VALID_ACTIONS}.")
        if self.terminated:
            raise RuntimeError("Cannot step in an already terminated episode.")

        if action == "right":
            next_state = min(self.state + 1, TERMINAL_STATE)
        else:
            next_state = max(self.state - 1, 0)

        self.steps += 1
        reached_terminal = next_state == TERMINAL_STATE
        reward = 1.0 if (reached_terminal and self.state != TERMINAL_STATE) else 0.0
        truncated = (not reached_terminal) and (self.steps >= self.step_cap)
        self.state = next_state
        self.terminated = reached_terminal or truncated
        return next_state, reward, reached_terminal, truncated


def replay_actions(actions: Sequence[str], step_cap: int = STEP_CAP) -> Dict[str, Any]:
    """Execute a fixed action sequence in ThreeStateChainEnv and collect transitions."""
    env = ThreeStateChainEnv(step_cap=step_cap)
    state = env.reset()
    transitions: List[Dict[str, Any]] = []
    total_reward = 0.0
    terminated = False
    truncated = False

    for action in actions:
        next_state, reward, terminated, truncated = env.step(action)
        total_reward += reward
        transitions.append(
            {
                "state": state,
                "action": action,
                "next_state": next_state,
                "reward": reward,
                "terminated": terminated,
            }
        )
        state = next_state
        if terminated or truncated:
            break

    return {
        "transitions": transitions,
        "total_reward": total_reward,
        "steps": len(transitions),
        "terminated": terminated,
        "hit_step_cap": truncated,
        "final_state": state,
    }


def load_fixture(csv_path: Path | str = FIXTURE_PATH) -> List[Dict[str, Any]]:
    """Load synthetic chain transitions and verify schema + physics consistency."""
    path = Path(csv_path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("Fixture CSV is empty.")
        missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        rows: List[Dict[str, Any]] = []
        for raw in reader:
            ep_id = (raw.get("episode_id") or "").strip()
            action = (raw.get("action") or "").strip()
            if not ep_id:
                raise ValueError("episode_id must be non-empty.")
            if action not in VALID_ACTIONS:
                raise ValueError(f"Invalid action '{action}' in episode '{ep_id}'.")
            state = int(raw["state"])
            next_state = int(raw["next_state"])
            reward = float(raw["reward"])
            term_raw = (raw.get("terminated") or "").strip()
            if term_raw not in ("True", "False"):
                raise ValueError(f"Invalid terminated flag '{term_raw}' in episode '{ep_id}'.")
            rows.append(
                {
                    "episode_id": ep_id,
                    "state": state,
                    "action": action,
                    "next_state": next_state,
                    "reward": reward,
                    "terminated": term_raw == "True",
                }
            )
    return rows


def group_episodes(rows: Sequence[Mapping[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    """Group transition rows by episode_id and validate each episode against ThreeStateChainEnv."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["episode_id"], []).append(dict(row))

    for ep_id, ep_rows in grouped.items():
        replay = replay_actions([r["action"] for r in ep_rows])
        if len(replay["transitions"]) != len(ep_rows):
            raise ValueError(f"Episode '{ep_id}' length does not match ThreeStateChainEnv dynamics.")
        for actual, expected in zip(ep_rows, replay["transitions"]):
            for key in ("state", "action", "next_state", "reward", "terminated"):
                if actual[key] != expected[key]:
                    raise ValueError(
                        f"Episode '{ep_id}' transition mismatch on {key}: "
                        f"{actual[key]} != {expected[key]}."
                    )
    return grouped


def split_episodes(
    grouped: Mapping[str, List[Dict[str, Any]]],
    episode_splits: Mapping[str, Sequence[str]] = EPISODE_SPLITS,
) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Separate episodes into strictly disjoint train/val/test dictionaries."""
    seen: Dict[str, str] = {}
    splits: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for split_name, ep_ids in episode_splits.items():
        splits[split_name] = {}
        for ep_id in ep_ids:
            if ep_id in seen:
                raise ValueError(f"Split leakage: episode '{ep_id}' in '{seen[ep_id]}' and '{split_name}'.")
            if ep_id not in grouped:
                raise ValueError(f"Missing episode '{ep_id}' for split '{split_name}'.")
            seen[ep_id] = split_name
            splits[split_name][ep_id] = grouped[ep_id]
    return splits


class AlwaysRightBaseline:
    """
    Simplest honest baseline for the three-state chain: selects the constant single
    action with highest average episode return on training episodes only.
    """

    is_naive_baseline = True

    def __init__(self) -> None:
        self.chosen_action: str | None = None
        self.train_action_returns: Dict[str, float] = {}

    def fit(self, train_episodes: Mapping[str, Sequence[Mapping[str, Any]]]) -> "AlwaysRightBaseline":
        if not train_episodes:
            raise ValueError("train_episodes must be non-empty.")
        totals: Dict[str, List[float]] = {act: [] for act in VALID_ACTIONS}
        for transitions in train_episodes.values():
            ep_return = sum(float(t["reward"]) for t in transitions)
            first_action = str(transitions[0]["action"])
            totals[first_action].append(ep_return)

        self.train_action_returns = {
            act: (sum(vals) / len(vals) if vals else 0.0) for act, vals in totals.items()
        }
        self.chosen_action = max(VALID_ACTIONS, key=lambda act: self.train_action_returns[act])
        return self

    def select_action(self, state: int) -> str:
        if self.chosen_action is None:
            raise RuntimeError("Baseline must be fit on training episodes before inference.")
        _ = state
        return self.chosen_action


class LinearNNPolicy:
    """
    Minimal 1-layer neural-network policy (logistic neuron p(right|s) = sigmoid(w*s + b))
    fit via bounded REINFORCE updates on training episodes only.
    """

    is_naive_baseline = False

    def __init__(self, seed: int = SEED, learning_rate: float = 0.5, epochs: int = 20) -> None:
        self.seed = seed
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weight = 0.0
        self.bias = 0.0
        self.fitted = False

    @staticmethod
    def _sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    def prob_right(self, state: int) -> float:
        return self._sigmoid(self.weight * float(state) + self.bias)

    def fit(self, train_episodes: Mapping[str, Sequence[Mapping[str, Any]]]) -> "LinearNNPolicy":
        if not train_episodes:
            raise ValueError("train_episodes must be non-empty.")
        rng = random.Random(self.seed)
        self.weight = rng.uniform(-0.05, 0.05)
        self.bias = 0.0

        # Train using only the declared training episodes (never val or test).
        ep_items = list(train_episodes.values())
        for _ in range(self.epochs):
            for transitions in ep_items:
                ep_return = sum(float(t["reward"]) for t in transitions)
                if ep_return == 0.0:
                    continue
                for tr in transitions:
                    s = float(tr["state"])
                    p_r = self.prob_right(int(s))
                    target = 1.0 if tr["action"] == "right" else 0.0
                    grad = (target - p_r) * ep_return
                    self.weight += self.learning_rate * grad * s
                    self.bias += self.learning_rate * grad
        self.fitted = True
        return self

    def select_action(self, state: int) -> str:
        if not self.fitted:
            raise RuntimeError("Policy must be fit on training episodes before inference.")
        return "right" if self.prob_right(state) >= 0.5 else "left"


def evaluate_policy_rollout(policy: Any, step_cap: int = STEP_CAP) -> Dict[str, Any]:
    """Run a single greedy rollout of a fitted policy on ThreeStateChainEnv."""
    env = ThreeStateChainEnv(step_cap=step_cap)
    state = env.reset()
    actions_taken: List[str] = []
    total_reward = 0.0
    terminated = False
    truncated = False

    while not (terminated or truncated):
        action = policy.select_action(state)
        actions_taken.append(action)
        state, reward, terminated, truncated = env.step(action)
        total_reward += reward

    return {
        "actions": actions_taken,
        "total_reward": total_reward,
        "steps": len(actions_taken),
        "terminated": terminated,
        "hit_step_cap": truncated,
        "final_state": state,
    }


def evaluate_fixed_episodes(episodes: Mapping[str, Sequence[Mapping[str, Any]]]) -> Dict[str, Any]:
    """Summarize total rewards and termination status on fixed held-out episodes."""
    per_episode: Dict[str, Dict[str, Any]] = {}
    for ep_id, transitions in episodes.items():
        replay = replay_actions([t["action"] for t in transitions])
        per_episode[ep_id] = {
            "actions": [t["action"] for t in transitions],
            "total_reward": replay["total_reward"],
            "steps": replay["steps"],
            "terminated": replay["terminated"],
            "hit_step_cap": replay["hit_step_cap"],
            "final_state": replay["final_state"],
        }
    mean_reward = sum(v["total_reward"] for v in per_episode.values()) / len(per_episode)
    return {
        "episodes": per_episode,
        "mean_reward": mean_reward,
    }


def run_pipeline(csv_path: Path | str = FIXTURE_PATH, seed: int = SEED) -> Dict[str, Any]:
    """Run training-only fit and held-out chain evaluation."""
    rows = load_fixture(csv_path)
    grouped = group_episodes(rows)
    splits = split_episodes(grouped)

    baseline = AlwaysRightBaseline().fit(splits["train"])
    nn_policy = LinearNNPolicy(seed=seed).fit(splits["train"])

    return {
        "task_id": "R33-T033",
        "seed": seed,
        "is_synthetic_smoke_fixture": True,
        "disclaimer": (
            "Synthetic three-state chain pipeline verification only; not CartPole or real-world "
            "reinforcement learning performance evidence."
        ),
        "split_episode_ids": {name: list(eps.keys()) for name, eps in splits.items()},
        "baseline": {
            "name": "always_right_baseline",
            "is_naive_baseline": baseline.is_naive_baseline,
            "chosen_action": baseline.chosen_action,
            "train_action_returns": baseline.train_action_returns,
            "rollout": evaluate_policy_rollout(baseline),
        },
        "linear_nn_policy": {
            "name": "linear_nn_policy",
            "is_naive_baseline": nn_policy.is_naive_baseline,
            "weight": round(nn_policy.weight, 6),
            "bias": round(nn_policy.bias, 6),
            "rollout": evaluate_policy_rollout(nn_policy),
        },
        "heldout_test_fixture": evaluate_fixed_episodes(splits["test"]),
    }


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
