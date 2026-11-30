import math
import unittest
from pipeline import load_fixture, run_smoke


class SmokeRunTests(unittest.TestCase):
    def test_bounded_cpu_smoke(self):
        records = load_fixture()["records"]
        result = run_smoke(records)
        self.assertEqual(len(records), 6)
        self.assertEqual(result["model"], "constant-naive")
        self.assertEqual(result["step_count"], 1)
        self.assertLessEqual(result["step_count"], 20)
        self.assertTrue(math.isfinite(result["loss"]))
        self.assertEqual(result["prediction_count"], 6)
        self.assertEqual(len(result["predictions"]), 6)

    def test_fixture_contract(self):
        records = load_fixture()["records"]
        self.assertEqual(len({r["record_id"] for r in records}), 6)
        self.assertEqual(len({r["group_id"] for r in records}), 6)

    def test_too_many_samples_rejected(self):
        records = load_fixture()["records"]
        with self.assertRaisesRegex(ValueError, "32"):
            run_smoke(records * 6)


if __name__ == "__main__":
    unittest.main()
