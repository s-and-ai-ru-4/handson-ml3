"""Unit tests for R33-T044 three-state chain evaluation and metric cross-checks."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import IS_SYNTHETIC, SCHEMA, SPLITS, TRANSITIONS, ThreeStateChainEnv
from pipeline import (
    compute_binary_precision_recall,
    compute_mae,
    discount_and_normalize_rewards,
    discount_rewards,
    evaluate_rl_episodes,
    independent_crosscheck_rl_metrics,
    safe_divide,
    split_transitions_by_episode,
)


class TestR33T044(unittest.TestCase):
    """Offline, CPU-only bounded metric verification tests for R33-T044."""

    def test_three_state_chain_dynamics_and_fixture_schema(self):
        self.assertTrue(IS_SYNTHETIC)
        self.assertEqual(
            SCHEMA,
            ("episode_id", "state", "action", "next_state", "reward", "terminated"),
        )

        env = ThreeStateChainEnv(max_steps=5)
        right_rows = env.rollout("check_right", ["right", "right"])
        self.assertEqual(len(right_rows), 2)
        self.assertEqual(sum(r["reward"] for r in right_rows), 1.0)
        self.assertTrue(right_rows[-1]["terminated"])
        self.assertEqual(right_rows[-1]["next_state"], 2)

        left_rows = env.rollout("check_left", ["left"] * 5)
        self.assertEqual(len(left_rows), 5)
        self.assertEqual(sum(r["reward"] for r in left_rows), 0.0)
        self.assertFalse(left_rows[-1]["terminated"])
        self.assertEqual(left_rows[-1]["next_state"], 0)

        # Stepping past terminal state or using an unknown action must fail.
        env.rollout("terminal_probe", ["right", "right"])
        with self.assertRaises(RuntimeError):
            env.step("right")
        with self.assertRaises(ValueError):
            env.reset()
            env.step("jump")

    def test_disjoint_episode_splits_and_leakage_rejection(self):
        splits = split_transitions_by_episode(TRANSITIONS, SPLITS)
        train_ids = {r["episode_id"] for r in splits["train"]}
        val_ids = {r["episode_id"] for r in splits["validation"]}
        test_ids = {r["episode_id"] for r in splits["test"]}

        self.assertEqual(train_ids, {"ep_train_right", "ep_train_left", "ep_train_mixed"})
        self.assertEqual(val_ids, {"ep_val_right", "ep_val_left"})
        self.assertEqual(test_ids, {"ep_test_right", "ep_test_left"})
        self.assertTrue(train_ids.isdisjoint(val_ids))
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(val_ids.isdisjoint(test_ids))

        leaked_splits = {
            "train": ["ep_train_right", "ep_val_right"],
            "validation": ["ep_val_right", "ep_val_left"],
            "test": ["ep_test_right", "ep_test_left"],
        }
        with self.assertRaises(ValueError):
            split_transitions_by_episode(TRANSITIONS, leaked_splits)

    def test_rl_metrics_and_independent_crosscheck_agree(self):
        splits = split_transitions_by_episode(TRANSITIONS, SPLITS)
        for split_name, rows in splits.items():
            with self.subTest(split=split_name):
                primary = evaluate_rl_episodes(rows, discount_factor=0.9)
                crosscheck = independent_crosscheck_rl_metrics(rows, discount_factor=0.9)
                self.assertAlmostEqual(
                    primary["mean_episode_return"],
                    crosscheck["mean_episode_return"],
                    places=12,
                )
                self.assertAlmostEqual(
                    primary["mean_discounted_return"],
                    crosscheck["mean_discounted_return"],
                    places=12,
                )
                self.assertAlmostEqual(
                    primary["terminal_success_rate"],
                    crosscheck["terminal_success_rate"],
                    places=12,
                )
                self.assertAlmostEqual(
                    primary["mean_step_reward"],
                    crosscheck["mean_step_reward"],
                    places=12,
                )

        test_metrics = evaluate_rl_episodes(splits["test"], discount_factor=0.9)
        self.assertAlmostEqual(test_metrics["mean_episode_return"], 0.5, places=12)
        self.assertAlmostEqual(test_metrics["mean_discounted_return"], 0.45, places=12)
        self.assertAlmostEqual(test_metrics["terminal_success_rate"], 0.5, places=12)
        self.assertAlmostEqual(test_metrics["mean_step_reward"], 1.0 / 7.0, places=12)

        # Matches Chapter 18 Policy Gradients notebook worked example.
        self.assertEqual(discount_rewards([10, 0, -50], discount_factor=0.8), [-22.0, -40.0, -50.0])

    def test_zero_denominator_policies_and_canonical_examples(self):
        # Zero-std normalization behavior for constant-reward episodes (e.g., 5x left).
        normalized_zero = discount_and_normalize_rewards(
            [[0.0, 0.0, 0.0, 0.0, 0.0]],
            discount_factor=0.9,
            zero_std_policy="zero",
        )
        self.assertEqual(normalized_zero, [[0.0, 0.0, 0.0, 0.0, 0.0]])
        with self.assertRaises(ZeroDivisionError):
            discount_and_normalize_rewards(
                [[0.0, 0.0, 0.0, 0.0, 0.0]],
                discount_factor=0.9,
                zero_std_policy="raise",
            )

        self.assertEqual(safe_divide(1.0, 0.0, zero_division=0.0), 0.0)
        with self.assertRaises(ZeroDivisionError):
            safe_divide(1.0, 0.0, zero_division="raise")

        # Canonical classification and regression cross-check fixtures.
        clf = compute_binary_precision_recall([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertAlmostEqual(clf["precision"], 0.5, places=12)
        self.assertAlmostEqual(clf["recall"], 0.5, places=12)

        zero_clf = compute_binary_precision_recall([0, 0], [0, 0], zero_division=0.0)
        self.assertEqual(zero_clf, {"precision": 0.0, "recall": 0.0})
        with self.assertRaises(ZeroDivisionError):
            compute_binary_precision_recall([0, 0], [0, 0], zero_division="raise")

        self.assertAlmostEqual(compute_mae([1, 2, 3], [1, 3, 2]), 2.0 / 3.0, places=12)
        with self.assertRaises(ZeroDivisionError):
            compute_mae([], [], zero_division="raise")


if __name__ == "__main__":
    unittest.main()
