"""Duplicate-preserving scaffold diversity over all cascade-valid observations.

Empty-empty distance is 0, empty-nonempty is 1, and nonempty distance is
1 minus Morgan Tanimoto. The explicit empty identity avoids RDKit's zero-vector
zero-versus-zero behavior.
"""

from two_window_metrics import _scaffold, internal_diversity_with_duplicates

CONVENTION = (
    "empty-empty distance 0; empty-nonempty distance 1; "
    "nonempty distance 1-minus-Morgan-Tanimoto(radius=2,bits=2048)"
)


def inclusive_scaffold_diversity(valid_smiles):
    scaffolds = [_scaffold(smi) or "" for smi in valid_smiles]
    empty = sum(smi == "" for smi in scaffolds)
    # "" is the single empty-scaffold identity.
    value = internal_diversity_with_duplicates(scaffolds)
    nonempty = len(scaffolds) - empty
    diagnostic = (
        (len(scaffolds) ** 2 * value - 2 * empty * nonempty) / (nonempty**2)
        if nonempty and value is not None
        else None
    )
    return {
        "intdiv_scaf": value,
        "n_scaffold_observations": len(scaffolds),
        "n_empty_scaffold_observations": empty,
        "n_nonempty_scaffold_observations": nonempty,
        "n_empty_scaffold": empty,
        "n_nonempty_scaffold": nonempty,
        "intdiv_scaf_nonempty_diagnostic_derived": diagnostic,
        "scaffold_population": "all cascade-valid molecules; duplicates retained; empty category retained",
        "empty_scaffold_distance_convention": CONVENTION,
    }
