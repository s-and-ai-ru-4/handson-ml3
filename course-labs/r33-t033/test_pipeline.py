import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestThreeStateChainBaseline(unittest.TestCase):
    def test_chain_dynamics_right_right_and_five_left_actions(self):
        right_run = pipeline.replay_actions(["right", "right"])
        self.assertEqual(right_run["total_reward"], 1.0)
        self.assertEqual(right_run["steps"], 2)
        self.assertTrue(right_run["terminated"])
        self.assertFalse(right_run["hit_step_cap"])
        self.assertEqual(right_run["final_state"], 2)

        left_run = pipeline.replay_actions(["left", "left", "left", "left", "left"])
        self.assertEqual(left_run["total_reward"], 0.0)
        self.assertEqual(left_run["steps"], 5)
        self.assertFalse(left_run["terminated"])
        self.assertTrue(left_run["hit_step_cap"])
        self.assertEqual(left_run["final_state"], 0)

    def test_fixture_episodes_and_disjoint_splits(self):
        rows = pipeline.load_fixture()
        grouped = pipeline.group_episodes(rows)
        splits = pipeline.split_episodes(grouped)

        self.assertEqual(list(splits["train"].keys()), ["ep_train_1", "ep_train_2"])
        self.assertEqual(list(splits["val"].keys()), ["ep_val_1"])
        self.assertEqual(list(splits["test"].keys()), ["ep_right", "ep_left_cap"])

        heldout = pipeline.evaluate_fixed_episodes(splits["test"])
        self.assertEqual(heldout["episodes"]["ep_right"]["total_reward"], 1.0)
        self.assertEqual(heldout["episodes"]["ep_left_cap"]["total_reward"], 0.0)
        self.assertTrue(heldout["episodes"]["ep_left_cap"]["hit_step_cap"])
        self.assertAlmostEqual(heldout["mean_reward"], 0.5)

    def test_baseline_uses_training_data_only_and_compares_honestly(self):
        out = pipeline.run_pipeline(seed=42)
        self.assertTrue(out["is_synthetic_smoke_fixture"])
        self.assertTrue(out["baseline"]["is_naive_baseline"])
        self.assertEqual(out["baseline"]["chosen_action"], "right")
        self.assertEqual(out["baseline"]["rollout"]["actions"], ["right", "right"])
        self.assertEqual(out["baseline"]["rollout"]["total_reward"], 1.0)

        self.assertFalse(out["linear_nn_policy"]["is_naive_baseline"])
        self.assertEqual(out["linear_nn_policy"]["rollout"]["actions"], ["right", "right"])
        self.assertEqual(out["linear_nn_policy"]["rollout"]["total_reward"], 1.0)

    def test_unfitted_policy_rejected_and_bad_action_rejected(self):
        baseline = pipeline.AlwaysRightBaseline()
        with self.assertRaises(RuntimeError):
            baseline.select_action(0)

        nn_policy = pipeline.LinearNNPolicy()
        with self.assertRaises(RuntimeError):
            nn_policy.select_action(0)

        with self.assertRaises(ValueError):
            pipeline.replay_actions(["jump"])

    def test_split_leakage_is_rejected(self):
        rows = pipeline.load_fixture()
        grouped = pipeline.group_episodes(rows)
        with self.assertRaises(ValueError) as ctx:
            pipeline.split_episodes(
                grouped,
                episode_splits={
                    "train": ("ep_train_1", "ep_right"),
                    "val": ("ep_val_1",),
                    "test": ("ep_right", "ep_left_cap"),
                },
            )
        self.assertIn("Split leakage", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
