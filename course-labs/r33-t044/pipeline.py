"""R33-T044: RL evaluation metrics, Policy Gradients reward normalization, and cross-checks.

Explicitly defines episode-level (macro) vs step-weighted averaging and
zero-denominator policies, plus independent cross-checks for RL returns,
binary precision/recall, and regression MAE.
"""

import math
from numbers import Real
from typing import Any

VALID_ACTIONS = ("left", "right")
VALID_STATES = (0, 1, 2)


def safe_divide(numerator: float, denominator: float, zero_division: float | str = 0.0) -> float:
    """Divide with explicit zero-denominator policy (numeric fallback or 'raise')."""
    if denominator == 0.0:
        if zero_division == "raise":
            raise ZeroDivisionError("Zero denominator encountered")
        if isinstance(zero_division, bool) or not isinstance(zero_division, Real):
            raise ValueError(f"zero_division must be a real number or 'raise', got {zero_division!r}")
        return float(zero_division)
    return float(numerator) / float(denominator)


def validate_transitions(transitions: list[dict[str, Any]] | tuple[dict[str, Any], ...]) -> None:
    """Validate transition records against (episode_id, state, action, next_state, reward, terminated)."""
    if not isinstance(transitions, (list, tuple)) or len(transitions) == 0:
        raise ValueError("transitions must be a non-empty list or tuple")

    required_fields = ("episode_id", "state", "action", "next_state", "reward", "terminated")
    for idx, row in enumerate(transitions):
        if not isinstance(row, dict):
            raise ValueError(f"Transition at index {idx} must be a dict")
        for field in required_fields:
            if field not in row:
                raise ValueError(f"Transition at index {idx} missing field '{field}'")

        eid = row["episode_id"]
        if not isinstance(eid, str) or not eid.strip():
            raise ValueError(f"Invalid episode_id at index {idx}: {eid!r}")

        for s_field in ("state", "next_state"):
            s_val = row[s_field]
            if isinstance(s_val, bool) or not isinstance(s_val, int) or s_val not in VALID_STATES:
                raise ValueError(f"Invalid {s_field} for '{eid}': {s_val!r}")

        if row["action"] not in VALID_ACTIONS:
            raise ValueError(f"Invalid action for '{eid}': {row['action']!r}")

        reward = row["reward"]
        if isinstance(reward, bool) or not isinstance(reward, Real) or not math.isfinite(float(reward)):
            raise ValueError(f"Invalid reward for '{eid}': {reward!r}")

        if not isinstance(row["terminated"], bool):
            raise ValueError(f"terminated must be bool for '{eid}'")


def split_transitions_by_episode(
    transitions: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    splits: dict[str, list[str]],
) -> dict[str, list[dict[str, Any]]]:
    """Partition transitions cleanly by disjoint episode_id split assignments."""
    validate_transitions(transitions)
    expected_splits = ("train", "validation", "test")
    if set(splits.keys()) != set(expected_splits):
        raise ValueError("splits must declare train, validation, and test")

    episode_to_split: dict[str, str] = {}
    for split_name in expected_splits:
        eids = splits[split_name]
        if not eids:
            raise ValueError(f"{split_name} split cannot be empty")
        for eid in eids:
            if eid in episode_to_split:
                raise ValueError(f"Episode leakage detected: '{eid}' appears in multiple splits")
            episode_to_split[eid] = split_name

    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in expected_splits}
    for row in transitions:
        eid = row["episode_id"].strip()
        if eid not in episode_to_split:
            raise ValueError(f"Undeclared episode_id '{eid}'")
        grouped[episode_to_split[eid]].append(dict(row))

    for split_name in expected_splits:
        if not grouped[split_name]:
            raise ValueError(f"No transitions found for split '{split_name}'")
    return grouped


def discount_rewards(rewards: list[float] | tuple[float, ...], discount_factor: float = 0.9) -> list[float]:
    """Compute Policy Gradients discounted rewards via backward dynamic programming."""
    if not rewards:
        raise ValueError("rewards cannot be empty")
    if isinstance(discount_factor, bool) or not isinstance(discount_factor, Real) or not (0.0 <= float(discount_factor) <= 1.0):
        raise ValueError(f"discount_factor must be in [0, 1], got {discount_factor!r}")

    gamma = float(discount_factor)
    discounted = [float(r) for r in rewards]
    for step in range(len(discounted) - 2, -1, -1):
        discounted[step] += discounted[step + 1] * gamma
    return discounted


def discount_and_normalize_rewards(
    all_rewards: list[list[float]],
    discount_factor: float = 0.9,
    zero_std_policy: str = "zero",
) -> list[list[float]]:
    """Discount and normalize rewards across episodes with explicit zero-std handling."""
    if not all_rewards:
        raise ValueError("all_rewards cannot be empty")
    if zero_std_policy not in ("zero", "raise"):
        raise ValueError(f"Unsupported zero_std_policy '{zero_std_policy}'")

    all_discounted = [discount_rewards(rewards, discount_factor) for rewards in all_rewards]
    flat = [val for ep in all_discounted for val in ep]
    mean = sum(flat) / len(flat)
    variance = sum((val - mean) ** 2 for val in flat) / len(flat)
    std = math.sqrt(variance)

    if std == 0.0:
        if zero_std_policy == "raise":
            raise ZeroDivisionError("Reward standard deviation is zero during normalization")
        return [[0.0 for _ in ep] for ep in all_discounted]

    return [[(val - mean) / std for val in ep] for ep in all_discounted]


def evaluate_rl_episodes(
    transitions: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    discount_factor: float = 0.9,
    zero_division: float | str = 0.0,
) -> dict[str, Any]:
    """Evaluate RL transitions using backward discounting and explicit episode/step averaging."""
    validate_transitions(transitions)

    episodes: dict[str, list[dict[str, Any]]] = {}
    for row in transitions:
        episodes.setdefault(row["episode_id"], []).append(row)

    per_episode: dict[str, dict[str, Any]] = {}
    returns: list[float] = []
    discounted_returns: list[float] = []
    success_flags: list[int] = []
    total_reward_sum = 0.0
    total_steps = 0

    for eid, rows in episodes.items():
        rewards = [float(r["reward"]) for r in rows]
        disc = discount_rewards(rewards, discount_factor)
        ep_return = sum(rewards)
        terminated = bool(rows[-1]["terminated"])

        per_episode[eid] = {
            "steps": len(rows),
            "total_return": ep_return,
            "discounted_return": disc[0],
            "terminated": terminated,
        }
        returns.append(ep_return)
        discounted_returns.append(disc[0])
        success_flags.append(1 if terminated else 0)
        total_reward_sum += ep_return
        total_steps += len(rows)

    n_episodes = len(episodes)
    return {
        "episode_count": n_episodes,
        "total_steps": total_steps,
        "averaging": {
            "episode_level": "macro_mean_across_episodes",
            "step_level": "step_weighted_total_reward_over_total_steps",
        },
        "mean_episode_return": safe_divide(sum(returns), n_episodes, zero_division=zero_division),
        "mean_discounted_return": safe_divide(sum(discounted_returns), n_episodes, zero_division=zero_division),
        "terminal_success_rate": safe_divide(sum(success_flags), n_episodes, zero_division=zero_division),
        "mean_step_reward": safe_divide(total_reward_sum, total_steps, zero_division=zero_division),
        "episodes": per_episode,
    }


def independent_crosscheck_rl_metrics(
    transitions: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    discount_factor: float = 0.9,
    zero_division: float | str = 0.0,
) -> dict[str, Any]:
    """Independent forward-sum implementation to cross-check RL episode metrics."""
    validate_transitions(transitions)
    gamma = float(discount_factor)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in transitions:
        grouped.setdefault(row["episode_id"], []).append(row)

    ep_summaries: dict[str, dict[str, Any]] = {}
    for eid, rows in grouped.items():
        total_ret = 0.0
        disc_ret = 0.0
        for step_idx, row in enumerate(rows):
            r = float(row["reward"])
            total_ret += r
            disc_ret += (gamma ** step_idx) * r
        ep_summaries[eid] = {
            "steps": len(rows),
            "total_return": total_ret,
            "discounted_return": disc_ret,
            "terminated": bool(rows[-1]["terminated"]),
        }

    n_ep = len(ep_summaries)
    tot_steps = sum(ep["steps"] for ep in ep_summaries.values())
    tot_rewards = sum(ep["total_return"] for ep in ep_summaries.values())
    return {
        "mean_episode_return": safe_divide(tot_rewards, n_ep, zero_division=zero_division),
        "mean_discounted_return": safe_divide(
            sum(ep["discounted_return"] for ep in ep_summaries.values()),
            n_ep,
            zero_division=zero_division,
        ),
        "terminal_success_rate": safe_divide(
            sum(1 for ep in ep_summaries.values() if ep["terminated"]),
            n_ep,
            zero_division=zero_division,
        ),
        "mean_step_reward": safe_divide(tot_rewards, tot_steps, zero_division=zero_division),
        "episodes": ep_summaries,
    }


def compute_binary_precision_recall(
    y_true: list[int] | tuple[int, ...],
    y_pred: list[int] | tuple[int, ...],
    zero_division: float | str = 0.0,
) -> dict[str, float]:
    """Compute binary precision and recall with explicit zero-denominator behavior."""
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must have matching non-zero length")

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    precision = safe_divide(tp, tp + fp, zero_division=zero_division)
    recall = safe_divide(tp, tp + fn, zero_division=zero_division)
    return {"precision": precision, "recall": recall}


def compute_mae(
    y_true: list[float] | tuple[float, ...],
    y_pred: list[float] | tuple[float, ...],
    zero_division: float | str = "raise",
) -> float:
    """Compute regression Mean Absolute Error with explicit zero-denominator policy."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have matching length")
    total_error = sum(abs(float(yt) - float(yp)) for yt, yp in zip(y_true, y_pred))
    return safe_divide(total_error, len(y_true), zero_division=zero_division)


if __name__ == "__main__":
    from fixture import SPLITS, TRANSITIONS

    split_data = split_transitions_by_episode(TRANSITIONS, SPLITS)
    for split_name, rows in split_data.items():
        primary = evaluate_rl_episodes(rows, discount_factor=0.9)
        print(
            f"{split_name}: mean_episode_return={primary['mean_episode_return']:.4f}, "
            f"mean_discounted_return={primary['mean_discounted_return']:.4f}, "
            f"mean_step_reward={primary['mean_step_reward']:.4f}"
        )
