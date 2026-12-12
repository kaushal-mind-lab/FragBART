"""Test inclusive scaffold diversity with empty-scaffold observations."""

import unittest
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from inclusive_scaffold_diversity import inclusive_scaffold_diversity


class InclusiveScaffoldTests(unittest.TestCase):
    def test_all_acyclic_is_one_empty_category(self):
        result = inclusive_scaffold_diversity(["CCO", "CCN", "CCCC"])
        self.assertEqual(result["intdiv_scaf"], 0)
        self.assertEqual(result["n_scaffold_observations"], 3)
        self.assertEqual(result["n_empty_scaffold_observations"], 3)

    def test_empty_and_ring(self):
        self.assertAlmostEqual(
            inclusive_scaffold_diversity(["CCO", "c1ccccc1"])["intdiv_scaf"], 0.5
        )

    def test_repeated_empty_observations_keep_frequency(self):
        result = inclusive_scaffold_diversity(["CCO", "CCN", "c1ccccc1"])
        self.assertAlmostEqual(result["intdiv_scaf"], 4 / 9)
        self.assertEqual(result["n_scaffold_observations"], 3)
        self.assertEqual(result["n_empty_scaffold_observations"], 2)

    def test_weighted_result_matches_full_observation_matrix(self):
        molecules = ["CCO", "CCN", "c1ccccc1", "Cc1ccccc1", "C1CCCCC1", "C1CCCCC1"]
        scaffolds = [MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(s)) for s in molecules]
        fps = [AllChem.GetMorganFingerprintAsBitVect(s, 2, nBits=2048) for s in scaffolds]
        distances = []
        for i, left in enumerate(scaffolds):
            for j, right in enumerate(scaffolds):
                if left.GetNumAtoms() == right.GetNumAtoms() == 0:
                    distance = 0
                elif left.GetNumAtoms() == 0 or right.GetNumAtoms() == 0:
                    distance = 1
                else:
                    distance = 1 - DataStructs.TanimotoSimilarity(fps[i], fps[j])
                distances.append(distance)
        result = inclusive_scaffold_diversity(molecules)
        self.assertAlmostEqual(result["intdiv_scaf"], sum(distances) / len(distances), places=14)
        self.assertEqual(result["n_scaffold_observations"], len(molecules))


if __name__ == "__main__":
    unittest.main(verbosity=2)
