"""Build cascade and distribution windows from an ordered generation stream."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Callable, Iterable, Mapping, Sequence

sys.path = [p for p in sys.path if ".local" not in p]
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
PROTOCOL_ID = "cascade_first10000_attempts_distribution_first10000_valid_v1"
CASCADE_SIZE = 10_000
DISTRIBUTION_SIZE = 10_000
MINIMUM_ATTEMPTS = 20_000
PC_DESCRIPTORS = [
    "BertzCT",
    "MolLogP",
    "MolWt",
    "TPSA",
    "NumHAcceptors",
    "NumHDonors",
    "NumRotatableBonds",
    "NumAliphaticRings",
    "NumAromaticRings",
]


class DistributionWindowShortfall(ValueError):
    """Caller must extend the same stream; no smaller window is admissible."""

    def __init__(self, attempts, valid, required):
        self.attempts = attempts
        self.valid = valid
        self.required = required
        super().__init__(
            f"Only {valid} valid molecules in {attempts} attempts; "
            f"extend the same stream until at least {required} are available"
        )


def sha256_lines(values: Iterable[str]) -> str:
    h = hashlib.sha256()
    for value in values:
        h.update(str(value).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _chemical_atom_count(mol) -> int:
    """Attachment placeholders (atomic number zero) are not chemical atoms."""
    return sum(atom.GetAtomicNum() > 0 for atom in mol.GetAtoms())


@lru_cache(maxsize=262_144)
def largest_component_before_validity(raw_smiles: str | None) -> str | None:
    """Select the largest unsanitized component, then validate it.

    Invalid discarded components do not invalidate the selected component.
    Unreadable graphs are invalid. Explicit hydrogens count during selection;
    atomic-number-zero placeholders do not. Ties retain graph order.
    """
    if not isinstance(raw_smiles, str) or not raw_smiles.strip():
        return None
    try:
        graph = Chem.MolFromSmiles(raw_smiles, sanitize=False)
        if graph is None or graph.GetNumAtoms() == 0:
            return None
        components = Chem.GetMolFrags(graph, asMols=True, sanitizeFrags=False)
        selected = max(components, key=_chemical_atom_count)
        if _chemical_atom_count(selected) == 0:
            return None
        Chem.SanitizeMol(selected)
        selected = Chem.RemoveHs(selected)
        if selected.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(selected, canonical=True, isomericSmiles=False)
    except Exception:
        return None


_SAFE_CONVERTER = None
_BRACKET_SAFE_TO_SAFE = None


def bracketsafe_to_safe(raw: str) -> str:
    """Run the pinned GenMol Bracket-SAFE conversion."""
    global _BRACKET_SAFE_TO_SAFE
    if _BRACKET_SAFE_TO_SAFE is None:
        import ast
        import re

        default = (
            Path(__file__).resolve().parents[1]
            / "04_main_comparison_table2/external/genmol_official"
        )
        source = Path(os.environ.get("GENMOL_SOURCE_ROOT", default))
        path = source / "src/genmol/utils/bracket_safe_converter.py"
        tree = ast.parse(path.read_text())
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "bracketsafe2safe"
        )
        module = ast.Module(body=[function], type_ignores=[])
        namespace = {"re": re}
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
        _BRACKET_SAFE_TO_SAFE = namespace["bracketsafe2safe"]
    return _BRACKET_SAFE_TO_SAFE(raw)


def _safe_graph(raw: str, bracket_safe: bool = False):
    global _SAFE_CONVERTER
    from safe import SAFEConverter

    if _SAFE_CONVERTER is None:
        _SAFE_CONVERTER = SAFEConverter()
    if bracket_safe:
        raw = bracketsafe_to_safe(raw)
    repaired = _SAFE_CONVERTER._ensure_valid(raw)
    return Chem.MolFromSmiles(repaired, sanitize=False)


def _safe_cleanup_selected(selected):
    """Apply SAFE dummy cleanup after component selection."""
    import datamol as dm

    selected.UpdatePropertyCache(strict=False)
    try:
        query = Chem.MolFromSmarts("[$([#0]!-!:*);$([#0;D1])]")
        out = Chem.ReplaceSubstructs(selected, query, Chem.MolFromSmiles("C"), True)[0]
        selected = dm.remove_dummies(out)
    except Exception:
        # Match SAFEConverter.decoder's suppressed cleanup errors.
        pass
    return selected


@lru_cache(maxsize=262_144)
def canonicalize_attempt(
    raw: str | None, representation: str = "smiles", bracket_safe: bool = False
) -> str | None:
    """Decode, select the largest component, and return a stereo-free identity.

    SAFE cleanup and validity checks follow component selection. SELFIES is
    decoded before the same largest-component policy.
    """
    if representation not in ("safe", "selfies", "smiles"):
        raise ValueError(f"Unknown molecular representation: {representation}")
    if bracket_safe and representation != "safe":
        raise ValueError("Bracket-SAFE flag is valid only for SAFE representation")
    if not isinstance(raw, str) or not raw.strip():
        return None
    if representation == "smiles":
        return largest_component_before_validity(raw)
    try:
        if representation == "selfies":
            import selfies

            decoded = selfies.decoder(raw.replace(" ", ""))
            return largest_component_before_validity(decoded)
        graph = _safe_graph(raw, bracket_safe=bracket_safe)
        if graph is None or graph.GetNumAtoms() == 0:
            return None
        parts = Chem.GetMolFrags(graph, asMols=True, sanitizeFrags=False)
        selected = max(parts, key=_chemical_atom_count)
        if _chemical_atom_count(selected) == 0:
            return None
        selected = _safe_cleanup_selected(selected)
        Chem.SanitizeMol(selected)
        selected = Chem.RemoveHs(selected)
        if _chemical_atom_count(selected) == 0:
            return None
        return Chem.MolToSmiles(selected, canonical=True, isomericSmiles=False)
    except Exception:
        return None


@dataclass
class Windows:
    total_attempts: int
    cascade_attempts: int
    cascade_valid: list[str]
    cascade_unique: list[str]
    cascade_novel: list[str]
    cascade_recovered: list[str]
    distribution_valid: list[str]
    distribution_end_attempt: int
    total_valid_in_stream: int
    cascade_valid_attempt_indices: list[int]
    distribution_attempt_indices: list[int]

    def counts(self) -> dict:
        valid = len(self.cascade_valid)
        unique = len(self.cascade_unique)
        novel = len(self.cascade_novel)
        recovered = unique - novel
        duplicates = valid - unique
        invalid = self.cascade_attempts - valid
        assert recovered == len(self.cascade_recovered)
        assert novel + recovered + duplicates + invalid == self.cascade_attempts
        return {
            "n_attempts": self.cascade_attempts,
            "n_stream_attempts": self.total_attempts,
            "n_valid": valid,
            "n_unique_valid": unique,
            "n_novel_unique": novel,
            "n_invalid_attempts": invalid,
            "n_duplicate_valid": duplicates,
            "train_recovery_count_per_10k": recovered,
            "yield_per_10k": novel,
            "validity": valid / self.cascade_attempts,
            "uniqueness": unique / valid if valid else None,
            "novelty": novel / unique if unique else None,
            "cascade_accounting_total": novel + recovered + duplicates + invalid,
            "cascade_accounting_pass": True,
            "n_distribution_valid": len(self.distribution_valid),
            "distribution_end_attempt": self.distribution_end_attempt,
            "n_valid_in_entire_stream": self.total_valid_in_stream,
            "cascade_valid_sha256": sha256_lines(self.cascade_valid),
            "cascade_unique_sha256": sha256_lines(self.cascade_unique),
            "distribution_valid_sha256": sha256_lines(self.distribution_valid),
        }


def prepare_windows(
    raw_stream: Sequence[str | None],
    train_reference_set: set[str],
    cascade_size: int = CASCADE_SIZE,
    distribution_size: int = DISTRIBUTION_SIZE,
    minimum_attempts: int = MINIMUM_ATTEMPTS,
    representation: str = "smiles",
    bracket_safe: bool = False,
) -> Windows:
    if len(raw_stream) < minimum_attempts:
        raise ValueError(
            f"Expected at least {minimum_attempts} raw attempts; found {len(raw_stream)}"
        )
    if len(raw_stream) < cascade_size:
        raise ValueError("The complete fixed-attempt cascade window is absent")
    cascade, distribution, cascade_indices, distribution_indices = [], [], [], []
    n_valid = 0
    end = None
    for index, raw in enumerate(raw_stream):
        canonical = canonicalize_attempt(
            raw, representation=representation, bracket_safe=bracket_safe
        )
        if canonical is None:
            continue
        n_valid += 1
        if index < cascade_size:
            cascade.append(canonical)
            cascade_indices.append(index)
        if len(distribution) < distribution_size:
            distribution.append(canonical)
            distribution_indices.append(index)
            if len(distribution) == distribution_size:
                end = index + 1  # one-based number of raw attempts consumed
    if end is None:
        raise DistributionWindowShortfall(len(raw_stream), n_valid, distribution_size)
    unique = list(dict.fromkeys(cascade))
    novel = [s for s in unique if s not in train_reference_set]
    recovered = [s for s in unique if s in train_reference_set]
    result = Windows(
        len(raw_stream),
        cascade_size,
        cascade,
        unique,
        novel,
        recovered,
        distribution,
        end,
        n_valid,
        cascade_indices,
        distribution_indices,
    )
    counts = result.counts()
    assert len(result.distribution_valid) == distribution_size
    # Check the unrounded cascade metric identity.
    if cascade and unique:
        product = counts["validity"] * counts["uniqueness"] * counts["novelty"] * cascade_size
        assert np.isclose(product, len(novel), rtol=0, atol=1e-8)
    return result


@lru_cache(maxsize=262_144)
def _fingerprint(smiles: str, bits: int):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Previously valid canonical molecule cannot be fingerprinted: {smiles}")
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=bits)


def internal_diversity_with_duplicates(smiles: Sequence[str], bits: int = 2048) -> float | None:
    """MOSES IntDiv p=1 over ordered pairs, retaining duplicate frequency."""
    n = len(smiles)
    if n == 0:
        return None
    multiplicity = Counter(smiles)
    unique = list(multiplicity)
    weights = [multiplicity[s] for s in unique]
    fps = [_fingerprint(s, bits) for s in unique]
    similarity_sum = float(sum(w * w for w in weights))
    for i, fp in enumerate(fps):
        sims = DataStructs.BulkTanimotoSimilarity(fp, fps[i + 1 :])
        similarity_sum += 2 * weights[i] * sum(sim * w for sim, w in zip(sims, weights[i + 1 :]))
    value = 1 - similarity_sum / (n * n)
    assert -1e-12 <= value <= 1 + 1e-12
    return float(value)


@lru_cache(maxsize=262_144)
def _scaffold(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Scaffold input was not valid")
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        return None
    # Preserve scaffold multiplicity; input identities are stereo-free.
    return Chem.MolToSmiles(scaffold, canonical=True)


def scaffold_diversity_with_duplicates(smiles: Sequence[str]) -> tuple[float | None, int]:
    scaffolds = [_scaffold(s) for s in smiles]
    scaffolds = [s for s in scaffolds if s is not None]
    return internal_diversity_with_duplicates(scaffolds), len(scaffolds)


def nearest_neighbor_similarities_with_duplicates(smiles: Sequence[str]) -> np.ndarray:
    """GuacaMol ECFP4/4096 nearest-neighbor similarity, excluding self.

    Duplicate observations remain neighbors with similarity 1; only each
    observation's diagonal is excluded.
    """
    counts = Counter(smiles)
    unique = list(counts)
    fps = [_fingerprint(s, 4096) for s in unique]
    nearest = {}
    for i, smi in enumerate(unique):
        if counts[smi] > 1:
            nearest[smi] = 1.0
            continue
        others = fps[:i] + fps[i + 1 :]
        nearest[smi] = max(DataStructs.BulkTanimotoSimilarity(fps[i], others), default=0.0)
    return np.asarray([nearest[s] for s in smiles], dtype=np.float64)


def _canonicalize_without_deduplication(smiles: Sequence[str]) -> list[str]:
    from guacamol.utils.chemistry import canonicalize

    canonical = [canonicalize(s, include_stereocenters=False) for s in smiles]
    if any(s is None for s in canonical):
        raise ValueError(
            "Distribution standardization failed; silently dropping observations is prohibited"
        )
    assert len(canonical) == len(smiles)
    return canonical


class DistributionScorer:
    """Fixed-reference FCD and GuacaMol descriptor-KL with duplicates retained."""

    def __init__(
        self,
        train_kl_reference: Sequence[str],
        test_fcd_reference: Sequence[str],
        distribution_size: int = DISTRIBUTION_SIZE,
        device: str = "cuda",
    ):
        if (
            len(train_kl_reference) != distribution_size
            or len(test_fcd_reference) != distribution_size
        ):
            raise ValueError(
                "Each fixed reference must contain the complete distribution window size"
            )
        self.train_reference = list(train_kl_reference)
        self.test_reference = list(test_fcd_reference)
        self.size = distribution_size
        self.device = device
        self._train_descriptors = None
        self._train_nn = None
        self._chemnet = None
        self._test_stats = None

    def _kl_reference(self):
        if self._train_descriptors is None:
            from guacamol.utils.chemistry import calculate_pc_descriptors

            canonical = _canonicalize_without_deduplication(self.train_reference)
            descriptors = calculate_pc_descriptors(canonical, PC_DESCRIPTORS)
            if descriptors.shape != (self.size, len(PC_DESCRIPTORS)):
                raise ValueError("TRAIN KL descriptor extraction changed the reference population")
            self._train_descriptors = descriptors
            self._train_nn = nearest_neighbor_similarities_with_duplicates(canonical)
        return self._train_descriptors, self._train_nn

    def kl(self, valid_distribution: Sequence[str]) -> dict:
        if len(valid_distribution) != self.size:
            raise ValueError("KL requires the complete fixed-size distribution window")
        from guacamol.utils.chemistry import (
            calculate_pc_descriptors,
            continuous_kldiv,
            discrete_kldiv,
        )

        baseline, baseline_nn = self._kl_reference()
        canonical = _canonicalize_without_deduplication(valid_distribution)
        sampled = calculate_pc_descriptors(canonical, PC_DESCRIPTORS)
        if sampled.shape != (self.size, len(PC_DESCRIPTORS)):
            raise ValueError("KL descriptor extraction changed the generated population")
        kldivs = {}
        for i in range(4):
            kldivs[PC_DESCRIPTORS[i]] = float(
                continuous_kldiv(X_baseline=baseline[:, i], X_sampled=sampled[:, i])
            )
        for i in range(4, 9):
            kldivs[PC_DESCRIPTORS[i]] = float(
                discrete_kldiv(X_baseline=baseline[:, i], X_sampled=sampled[:, i])
            )
        nn = nearest_neighbor_similarities_with_duplicates(canonical)
        kldivs["internal_similarity"] = float(
            continuous_kldiv(X_baseline=baseline_nn, X_sampled=nn)
        )
        value = float(np.mean([np.exp(-v) for v in kldivs.values()]))
        if not np.isfinite(value):
            raise ValueError("KL returned a nonfinite value")
        return {
            "kl_train": value,
            "n_kl_gen_used": self.size,
            "n_kl_ref_used": self.size,
            "kl_generated_duplicates_retained": True,
            "kl_descriptor_kldivs": kldivs,
            "kl_generated_unique_count": len(set(canonical)),
        }

    def _fcd_stats(self, smiles: Sequence[str]):
        import fcd

        if self._chemnet is None:
            self._chemnet = fcd.load_ref_model()
        # Canonicalize element-wise to preserve order and process ownership.
        canonicalizer = fcd.canonical_smiles.__globals__["canonical"]
        canonical = list(map(canonicalizer, smiles))
        if any(s is None for s in canonical):
            raise ValueError(
                "FCD standardization failed; silently shrinking the distribution is prohibited"
            )
        if len(canonical) != self.size:
            raise ValueError("FCD requires the complete fixed-size distribution window")
        activations = fcd.get_predictions(
            self._chemnet, canonical, batch_size=128, n_jobs=0, device=self.device
        )
        if activations.shape[0] != self.size:
            raise ValueError("ChemNet inference changed the distribution population")
        return np.mean(activations, axis=0), np.cov(activations.T)

    def fcd(self, valid_distribution: Sequence[str]) -> dict:
        if len(valid_distribution) != self.size:
            raise ValueError("FCD requires the complete fixed-size distribution window")
        import fcd

        if self._test_stats is None:
            self._test_stats = self._fcd_stats(self.test_reference)
        mu, cov = self._fcd_stats(valid_distribution)
        value = float(fcd.calculate_frechet_distance(mu, cov, *self._test_stats))
        if not np.isfinite(value):
            raise ValueError("FCD returned a nonfinite value")
        return {
            "raw_fcd_test": value,
            "n_fcd_gen_used": self.size,
            "n_fcd_ref_used": self.size,
            "fcd_generated_duplicates_retained": True,
        }


def score_windows(
    windows: Windows,
    genuine_classifier: Callable[[Sequence[str]], Sequence[bool]],
    distribution_scorer: DistributionScorer,
) -> dict:
    row = windows.counts()
    genuine_flags = list(genuine_classifier(windows.cascade_novel))
    if len(genuine_flags) != len(windows.cascade_novel):
        raise ValueError("Genuine classifier changed the novel population")
    genuine = sum(bool(flag) for flag in genuine_flags)
    scaffold_diversity, n_scaffolds = scaffold_diversity_with_duplicates(windows.cascade_valid)
    row.update(
        {
            "protocol_id": PROTOCOL_ID,
            "genuine_yield_per_10k": genuine,
            "near_duplicate_novel_count_per_10k": len(windows.cascade_novel) - genuine,
            "intdiv_mol": internal_diversity_with_duplicates(windows.cascade_valid),
            "intdiv_scaf": scaffold_diversity,
            "n_scaffold_observations": n_scaffolds,
        }
    )
    row.update(distribution_scorer.fcd(windows.distribution_valid))
    row.update(distribution_scorer.kl(windows.distribution_valid))
    assert (
        row["yield_per_10k"]
        + row["train_recovery_count_per_10k"]
        + row["n_duplicate_valid"]
        + row["n_invalid_attempts"]
        == windows.cascade_attempts
    )
    assert genuine + row["near_duplicate_novel_count_per_10k"] == row["yield_per_10k"]
    return row


def save_window_artifact(windows: Windows, path: Path, source: Mapping | None = None):
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    records = []
    for name, values, indices in (
        ("cascade_valid", windows.cascade_valid, windows.cascade_valid_attempt_indices),
        ("distribution_valid", windows.distribution_valid, windows.distribution_attempt_indices),
    ):
        records.extend(
            {
                "window": name,
                "window_position": i,
                "raw_attempt_index": index,
                "canonical_smiles": smi,
            }
            for i, (index, smi) in enumerate(zip(indices, values))
        )
    pd.DataFrame(records).to_parquet(path, compression="zstd", index=False)
    path.with_suffix(".json").write_text(
        json.dumps({"source": dict(source or {}), **windows.counts()}, indent=2) + "\n"
    )
