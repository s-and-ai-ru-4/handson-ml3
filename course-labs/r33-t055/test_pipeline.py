import unittest
from pipeline import accuracy, fixed_split_evaluation, fit_majority, load_fixture


class BaselineTests(unittest.TestCase):
    def test_fixed_held_out_evaluation(self):
        fixture = load_fixture()
        result = fixed_split_evaluation(fixture["records"], fixture["splits"])
        self.assertEqual(result["majority_class"], 0)
        self.assertEqual(result["predictions"], [0])
        self.assertEqual(result["accuracy"], 0.0)

    def test_training_only_parameter(self):
        fixture = load_fixture()
        train_ids = set(fixture["splits"]["train"])
        train = [r for r in fixture["records"] if r["record_id"] in train_ids]
        self.assertEqual(fit_majority(train), 0)

    def test_ties_rejected_and_accuracy_shape(self):
        with self.assertRaisesRegex(ValueError, "tied"):
            fit_majority([{"label": 0}, {"label": 1}])
        self.assertEqual(accuracy([0, 1, 1], [0, 0, 1]), 2 / 3)


if __name__ == "__main__":
    unittest.main()
