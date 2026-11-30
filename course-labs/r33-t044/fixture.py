"""Synthetic three-state chain environment and transition fixture for R33-T044.

All observations are simulated strictly for RL metric verification, not
CartPole/Atari benchmarks or evidence of real-world performance.
"""

import json
from pathlib import Path

FIXTURE_PATH = Path(__file__).resolve().parent / "fixture.json"


class ThreeStateChainEnv:
    """Deterministic three-state chain starting at state 0 with terminal state 2."""

    def __init__(self, max_steps: int = 5):
        self.start_state = 0
        self.terminal_state = 2
        self.max_steps = max_steps
        self.state = self.start_state
        self.steps = 0

    def reset(self) -> int:
        self.state = self.start_state
        self.steps = 0
        return self.state

    def step(self, action: str) -> tuple[int, float, bool]:
        if action not in ("left", "right"):
            raise ValueError(f"Unsupported action '{action}'; expected 'left' or 'right'")
        if self.state == self.terminal_state:
            raise RuntimeError("Cannot step in an already terminated episode")

        self.steps += 1
        if action == "right":
            next_state = min(self.terminal_state, self.state + 1)
        else:
            next_state = max(0, self.state - 1)

        terminated = next_state == self.terminal_state
        reward = 1.0 if terminated else 0.0
        self.state = next_state
        return next_state, reward, terminated

    def rollout(self, episode_id: str, actions: list[str] | tuple[str, ...]) -> list[dict]:
        """Execute up to max_steps actions and return transitions matching the contract schema."""
        state = self.reset()
        rows: list[dict] = []
        for action in actions[: self.max_steps]:
            next_state, reward, terminated = self.step(action)
            rows.append(
                {
                    "episode_id": episode_id,
                    "state": state,
                    "action": action,
                    "next_state": next_state,
                    "reward": reward,
                    "terminated": terminated,
                }
            )
            state = next_state
            if terminated:
                break
        return rows


def load_fixture(path=FIXTURE_PATH) -> dict:
    """Load the synthetic fixture payload."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


_PAYLOAD = load_fixture()
IS_SYNTHETIC = bool(_PAYLOAD["is_synthetic"])
SCHEMA = tuple(_PAYLOAD["schema"])
SPLITS = _PAYLOAD["splits"]
TRANSITIONS = tuple(_PAYLOAD["transitions"])


if __name__ == "__main__":
    env = ThreeStateChainEnv()
    right_rollout = env.rollout("demo_right", ["right", "right"])
    left_rollout = env.rollout("demo_left", ["left"] * 5)
    print("Synthetic fixture:", IS_SYNTHETIC)
    print("[right, right] total reward:", sum(r["reward"] for r in right_rollout))
    print("5x [left] total reward:", sum(r["reward"] for r in left_rollout))
