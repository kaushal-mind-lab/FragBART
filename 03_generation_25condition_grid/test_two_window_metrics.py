"""Behavioral checks for the two-window population protocol."""

import unittest
from collections import Counter
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
import two_window_metrics as m


class LargestComponentPolicyTests(unittest.TestCase):
    def test_invalid_discarded_component_does_not_gate_valid_largest(self):
        raw = "CCCCC.C=[N](C)C"
        self.assertIsNone(Chem.MolFromSmiles(raw))
        self.assertEqual(m.canonicalize_attempt(raw, "smiles"), "CCCCC")
        self.assertEqual(m.canonicalize_attempt(raw, "safe"), "CCCCC")

    def test_invalid_selected_largest_is_not_replaced_by_smaller_valid(self):
        raw = "C=[N](C)C.CC"
        self.assertIsNone(m.canonicalize_attempt(raw, "smiles"))
        self.assertIsNone(m.canonicalize_attempt(raw, "safe"))

    def test_ties_use_original_component_order(self):
        self.assertIsNone(m.canonicalize_attempt("C=[NH2].CC", "smiles"))
        self.assertEqual(m.canonicalize_attempt("CC.C=[NH2]", "smiles"), "CC")

    def test_safe_placeholders_cannot_win_atom_count_tie(self):
        # SAFE repair adds one dummy to CC1; selection counts chemical atoms.
        self.assertEqual(m.canonicalize_attempt("CC1.CCC", "safe"), "CCC")

    def test_bad_syntax_and_empty_observations_remain_invalid(self):
        for raw in (None, "", " ", ".", "CC1.CC", "*.*"):
            self.assertIsNone(m.canonicalize_attempt(raw, "smiles"), raw)

    def test_valid_representations_share_identity_without_stereo(self):
        import selfies
        from safe import SAFEConverter

        converter = SAFEConverter()
        for smi in (
            "CCOC(=O)c1ccccc1",
            "C[NH2+]C",
            "O=C(O)C",
            "CC(=O)NC1CCCCC1",
            "C[C@H](O)C(=O)O",
        ):
            expected = m.canonicalize_attempt(smi, "smiles")
            safe = converter.encoder(smi, allow_empty=True)
            self.assertEqual(m.canonicalize_attempt(safe, "safe"), expected, (smi, safe))
            self.assertEqual(m.canonicalize_attempt(selfies.encoder(smi), "selfies"), expected)
        self.assertNotEqual(
            m.canonicalize_attempt("C[NH2+]C", "smiles"), m.canonicalize_attempt("CNC", "smiles")
        )

    def test_bracket_safe_uses_real_genmol_rule(self):
        raw = "c1ccccc1C<0>.N<0>"
        converted = m.bracketsafe_to_safe(raw)
        self.assertEqual(converted, "c1ccccc1C2.N2")
        self.assertEqual(
            m.canonicalize_attempt(raw, "safe", True),
            m.canonicalize_attempt("NCc1ccccc1", "smiles"),
        )


class WindowPopulationTests(unittest.TestCase):
    def setUp(self):
        self.raw = [
            None,
            "CCO",
            "OCC",
            "CCN",
            "CCN",
            "CC",
            "CCO",
            None,
            "C1CC1",
            "CCCl",
            "CCBr",
            "CCCC",
        ]

    def test_cascade_accounting_and_distribution_are_distinct(self):
        windows = m.prepare_windows(
            self.raw, {"CCO"}, cascade_size=6, distribution_size=7, minimum_attempts=12
        )
        counts = windows.counts()
        self.assertEqual(
            (counts["n_valid"], counts["n_unique_valid"], counts["n_novel_unique"]), (5, 3, 2)
        )
        self.assertEqual(
            (
                counts["n_invalid_attempts"],
                counts["n_duplicate_valid"],
                counts["train_recovery_count_per_10k"],
            ),
            (1, 2, 1),
        )
        self.assertEqual(
            counts["yield_per_10k"]
            + counts["train_recovery_count_per_10k"]
            + counts["n_duplicate_valid"]
            + counts["n_invalid_attempts"],
            6,
        )
        self.assertAlmostEqual(counts["validity"] * counts["uniqueness"] * counts["novelty"] * 6, 2)
        self.assertEqual(windows.distribution_end_attempt, 9)
        self.assertEqual(windows.distribution_attempt_indices, [1, 2, 3, 4, 5, 6, 8])
        self.assertEqual(len(windows.distribution_valid), 7)
        self.assertEqual(Counter(windows.distribution_valid)["CCO"], 3)
        self.assertEqual(len(set(windows.distribution_valid)), 4)
        self.assertIn("CCO", windows.distribution_valid)  # No novelty filter.

    def test_distribution_shortfall_requires_more_attempts(self):
        with self.assertRaises(m.DistributionWindowShortfall) as caught:
            m.prepare_windows([None] * 17_500 + ["CCO"] * 2_500, set())
        self.assertEqual(caught.exception.attempts, 20000)
        self.assertEqual(caught.exception.valid, 2500)
        self.assertEqual(caught.exception.required, 10000)

    def test_production_requires_at_least_twenty_thousand_attempts(self):
        with self.assertRaises(ValueError):
            m.prepare_windows(["CCO"] * 19999, set())

    def test_distribution_window_keeps_duplicates_and_uses_later_attempts(self):
        raw = [None] * 100 + ["CCO"] * 19900
        windows = m.prepare_windows(raw, set())
        self.assertEqual(len(windows.cascade_valid), 9900)
        self.assertEqual(len(windows.distribution_valid), 10000)
        self.assertEqual(windows.distribution_end_attempt, 10100)
        self.assertEqual(windows.counts()["n_duplicate_valid"], 9899)
        self.assertEqual(windows.counts()["cascade_accounting_total"], 10000)


class DuplicateSensitiveMetricsTests(unittest.TestCase):
    def test_nearest_neighbor_matches_official_full_matrix_with_duplicates(self):
        from guacamol.utils.chemistry import calculate_internal_pairwise_similarities

        molecules = ["CCO", "CCO", "CCN", "c1ccccc1", "CCCl"]
        official = calculate_internal_pairwise_similarities(molecules).max(axis=1)
        actual = m.nearest_neighbor_similarities_with_duplicates(molecules)
        np.testing.assert_array_equal(actual, official)
        self.assertEqual(actual[0], 1)
        self.assertEqual(actual[1], 1)
        self.assertEqual(m.nearest_neighbor_similarities_with_duplicates(["CCO"])[0], 0)

    def test_internal_diversity_matches_observation_level_ordered_pairs(self):
        molecules = ["CCO"] * 3 + ["CCN"] + ["c1ccccc1"] * 2
        fps = [
            AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, nBits=2048)
            for s in molecules
        ]
        brute = 1 - sum(sum(DataStructs.BulkTanimotoSimilarity(fp, fps)) for fp in fps) / (
            len(fps) ** 2
        )
        self.assertAlmostEqual(m.internal_diversity_with_duplicates(molecules), brute, places=14)
        self.assertNotAlmostEqual(
            m.internal_diversity_with_duplicates(molecules),
            m.internal_diversity_with_duplicates(list(dict.fromkeys(molecules))),
            places=6,
        )

    def test_scaffold_frequency_and_empty_exclusion(self):
        molecules = ["c1ccccc1", "Cc1ccccc1", "C1CCCCC1", "CCO"]
        score, n = m.scaffold_diversity_with_duplicates(molecules)
        self.assertEqual(n, 3)
        self.assertAlmostEqual(
            score,
            m.internal_diversity_with_duplicates(["c1ccccc1", "c1ccccc1", "C1CCCCC1"]),
            places=14,
        )

    def test_kl_matches_official_functions_without_deduplicating(self):
        from guacamol.utils.chemistry import (
            calculate_pc_descriptors,
            calculate_internal_pairwise_similarities,
            canonicalize,
            continuous_kldiv,
            discrete_kldiv,
        )

        reference = [
            "CCO",
            "CCN",
            "CCCl",
            "CCBr",
            "CCC",
            "CCCC",
            "c1ccccc1",
            "Cc1ccccc1",
            "C1CCCCC1",
            "CC(=O)O",
            "CCOC(=O)C",
            "CC(=O)NC",
        ]
        sampled = [
            "CCO",
            "CCO",
            "CCO",
            "CCN",
            "CCCl",
            "CCBr",
            "CCC",
            "CCCC",
            "c1ccccc1",
            "Cc1ccccc1",
            "C1CCCCC1",
            "CC(=O)O",
        ]
        scorer = m.DistributionScorer(reference, reference, distribution_size=12, device="cpu")
        output = scorer.kl(sampled)
        baseline = [canonicalize(s, include_stereocenters=False) for s in reference]
        generated = [canonicalize(s, include_stereocenters=False) for s in sampled]
        d0 = calculate_pc_descriptors(baseline, m.PC_DESCRIPTORS)
        d1 = calculate_pc_descriptors(generated, m.PC_DESCRIPTORS)
        kls = [
            continuous_kldiv(d0[:, i], d1[:, i]) if i < 4 else discrete_kldiv(d0[:, i], d1[:, i])
            for i in range(9)
        ]
        nn0 = calculate_internal_pairwise_similarities(baseline).max(axis=1)
        nn1 = calculate_internal_pairwise_similarities(generated).max(axis=1)
        kls.append(continuous_kldiv(nn0, nn1))
        self.assertAlmostEqual(
            output["kl_train"], float(np.mean(np.exp(-np.asarray(kls)))), places=13
        )
        self.assertEqual(output["n_kl_gen_used"], 12)
        self.assertEqual(output["kl_generated_unique_count"], 10)
        self.assertTrue(output["kl_generated_duplicates_retained"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
