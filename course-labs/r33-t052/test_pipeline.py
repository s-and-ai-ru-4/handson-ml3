import unittest
from pipeline import create_split_manifest, fixed_centroid_assignments, load_fixture


class SplitManifestTests(unittest.TestCase):
    def test_fixture_and_assignments(self):
        fixture = load_fixture()
        assignments = fixed_centroid_assignments(fixture["records"])
        self.assertEqual([assignments["p" + str(i)] for i in range(1, 7)], [0, 0, 0, 1, 1, 1])

    def test_manifest_is_disjoint_and_repeatable(self):
        records = load_fixture()["records"]
        first = create_split_manifest(records)
        second = create_split_manifest(records)
        self.assertEqual(first, second)
        sets = [set(first[name]) for name in ("train", "validation", "test")]
        self.assertTrue(sets[0].isdisjoint(sets[1]))
        self.assertTrue(sets[0].isdisjoint(sets[2]))
        self.assertTrue(sets[1].isdisjoint(sets[2]))

    def test_duplicate_and_overlap_rejected(self):
        records = load_fixture()["records"]
        duplicate = records + [records[0].copy()]
        with self.assertRaisesRegex(ValueError, "duplicate record_id"):
            create_split_manifest(duplicate)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            from pipeline import validate_manifest
            validate_manifest({"train": ["p1"], "validation": ["p1"], "test": ["p2"]})


if __name__ == "__main__":
    unittest.main()
