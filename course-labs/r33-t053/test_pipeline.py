import unittest
from pipeline import binary_precision_recall, load_fixture, mean_absolute_error


class MetricTests(unittest.TestCase):
    def test_classification_example(self):
        metrics = binary_precision_recall([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertEqual(metrics, {"precision": 0.5, "recall": 0.5})

    def test_zero_denominator(self):
        self.assertEqual(binary_precision_recall([0, 0], [0, 0]), {"precision": 0.0, "recall": 0.0})

    def test_regression_example(self):
        self.assertEqual(mean_absolute_error([1, 2, 3], [1, 3, 2]), 2 / 3)

    def test_synthetic_images(self):
        fixture = load_fixture()
        records = fixture["records"]
        self.assertEqual(len(records), 6)
        self.assertEqual(len({r["record_id"] for r in records}), 6)
        self.assertEqual(len({r["group_id"] for r in records}), 6)
        self.assertTrue(all(len(r["pixels"]) == 4 and all(len(row) == 4 for row in r["pixels"]) for r in records))


if __name__ == "__main__":
    unittest.main()
