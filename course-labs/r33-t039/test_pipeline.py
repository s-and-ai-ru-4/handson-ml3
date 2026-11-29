import sys
import unittest
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import pipeline  # noqa: E402


class TestTextInputPerturbations(unittest.TestCase):
    def test_fixture_contract_and_splits(self):
        rows = pipeline.load_fixture()
        self.assertEqual(len(rows), 6)
        self.assertEqual([r["record_id"] for r in rows], ["t1", "t2", "t3", "t4", "t5", "t6"])
        self.assertEqual(
            [r["text"] for r in rows],
            ["red apple", "green apple", "blue sky", "dark sky", "red fruit", "blue cloud"],
        )
        self.assertEqual([r["label"] for r in rows], [1, 1, 0, 0, 1, 0])

        splits = pipeline.split_fixture(rows)
        self.assertEqual([r["record_id"] for r in splits["train"]], ["t1", "t3"])
        self.assertEqual([r["record_id"] for r in splits["val"]], ["t2", "t4"])
        self.assertEqual([r["record_id"] for r in splits["test"]], ["t5", "t6"])

    def test_record_order_permutation_preserves_aligned_results(self):
        res = pipeline.run_perturbation_check(seed=42)
        self.assertEqual(res["data_source"], "synthetic_text_fixture_only")
        self.assertTrue(res["order_invariant_after_id_alignment"])

        forward_map = pipeline.align_by_record_id(res["test_forward"])
        reversed_map = pipeline.align_by_record_id(res["test_reversed_batch"])
        self.assertEqual(forward_map, reversed_map)
        self.assertEqual(forward_map["t5"]["token_ids"], [2, 1, 0, 0])
        self.assertEqual(forward_map["t5"]["score_pos"], 0.71785)
        self.assertEqual(forward_map["t5"]["predicted_label"], 1)
        self.assertEqual(forward_map["t6"]["token_ids"], [4, 1, 0, 0])
        self.assertEqual(forward_map["t6"]["score_pos"], 0.28215)
        self.assertEqual(forward_map["t6"]["predicted_label"], 0)

    def test_unseen_tokens_map_to_explicit_unk_fallback(self):
        rows = pipeline.load_fixture()
        splits = pipeline.split_fixture(rows)
        model = pipeline.fit_encoder_decoder_scorer(splits["train"], seed=42)

        oov_res = pipeline.predict_records(
            model,
            [{"record_id": "u1", "text": "purple planet"}],
        )[0]
        self.assertEqual(oov_res["token_ids"], [1, 1, 0, 0])
        self.assertEqual(oov_res["unk_count"], 2)
        self.assertTrue(oov_res["used_unk_fallback"])
        self.assertTrue(oov_res["all_oov_fallback"])
        self.assertEqual(oov_res["score_pos"], 0.5)
        self.assertEqual(oov_res["predicted_label"], 0)

    def test_rejects_missing_fields_and_length_overflow(self):
        rows = pipeline.load_fixture()
        splits = pipeline.split_fixture(rows)
        model = pipeline.fit_encoder_decoder_scorer(splits["train"], seed=42)

        with self.assertRaises(ValueError):
            pipeline.predict_records(model, [{"record_id": "bad_missing"}])

        with self.assertRaises(ValueError):
            pipeline.predict_records(model, [{"record_id": "bad_empty", "text": "   "}])

        with self.assertRaises(ValueError):
            pipeline.predict_records(
                model,
                [{"record_id": "bad_long", "text": "red green blue dark sky"}],
            )


if __name__ == "__main__":
    unittest.main()
