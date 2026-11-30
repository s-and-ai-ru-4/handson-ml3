import unittest
from pipeline import load_fixture, validate_records


class SchemaValidatorTests(unittest.TestCase):
    def test_valid_fixture(self):
        fixture = load_fixture()
        self.assertEqual(len(fixture["records"]), 6)
        self.assertEqual(validate_records(fixture["records"]), [])

    def test_missing_duplicate_and_malformed_fields(self):
        records = [
            {"record_id": "t1", "text": "ok", "label": 1},
            {"record_id": "t1", "text": "duplicate", "label": 0},
            {"record_id": "", "text": "", "label": "1"},
            {"record_id": "t4", "text": 255, "label": 2},
        ]
        failures = validate_records(records)
        reasons = {(f["record_id"], f["field"], f["reason"]) for f in failures}
        self.assertIn(("t1", "record_id", "duplicate record_id"), reasons)
        self.assertIn(("<missing>", "record_id", "missing or invalid record_id"), reasons)
        self.assertIn(("<missing>", "text", "missing or malformed text"), reasons)
        self.assertIn(("<missing>", "label", "label must be integer 0 or 1"), reasons)
        self.assertIn(("t4", "text", "missing or malformed text"), reasons)

    def test_expected_result_change_fails(self):
        fixture = load_fixture()
        self.assertEqual(len(fixture["records"]), 6)
        self.assertEqual([r["text"] for r in fixture["records"]][0], "red apple")


if __name__ == "__main__":
    unittest.main()
