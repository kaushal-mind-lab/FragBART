"""Attachment-invariant fragment identity and the invalid-output rule."""

import unittest

from score_masked_fragments import fragment_key, masked_fragments, score_case


class FragmentIdentityTests(unittest.TestCase):
    def test_attachment_numbers_do_not_change_identity(self):
        self.assertEqual(fragment_key("C=6C3"), fragment_key("C=1C2"))
        self.assertEqual(fragment_key("O34"), fragment_key("O12"))
        self.assertEqual(fragment_key("c18cccc(O)c1"), fragment_key("c12cccc(O)c1"))

    def test_internal_ring_is_not_an_attachment(self):
        self.assertEqual(fragment_key("c1ccccc1"), "c1ccccc1")

    def test_mask_alignment_uses_original_order(self):
        original = "C=6C3.O34.c1ccccc1"
        corrupted = "[CLS]C=6C3.[MASK].c1ccccc1[SEP]"
        self.assertEqual(masked_fragments(original, corrupted), ["O34"])

    def test_invalid_output_scores_zero_and_keeps_every_fragment(self):
        record = {
            "idx": 0,
            "original_safe": "C=6C3.O34",
            "corrupted_encoder": "[CLS][MASK].O34[SEP]",
            "lcc_valid": False,
            "generated_lcc_smiles": None,
        }
        scored = score_case(
            record,
            {"keys": {}, "fps": {}, "fragment_keys": {}, "fragment_mols": {}, "query_fps": {}},
        )
        self.assertEqual(scored["recovery"], 0.0)
        self.assertEqual(scored["fragment_tanimotos"], [0.0])
        self.assertEqual(scored["n_masked"], 1)


if __name__ == "__main__":
    unittest.main()
