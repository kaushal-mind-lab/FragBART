"""Shared scoring utilities for native and matched model pools."""

# Connectivity is reported separately from primary validity. Excluding
# disconnected molecules and rewriting them to their largest fragment are
# distinct, non-default analyses.

import os
import multiprocessing as mp
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

GENUINE_YIELD_TANIMOTO_THRESHOLD = 0.7
FP_RADIUS = 2
FP_NBITS = 2048

_GENUINE_WORKER_TRAIN_FPS = None
_GENUINE_WORKER_THRESHOLD = None


def parse_valid_smiles(raw_smiles: str):
    """Return canonical SMILES and connectivity, or ``(None, None)``.

    Empty and zero-atom molecules are invalid. Disconnected molecules retain
    their full multi-fragment identity.
    """
    if not raw_smiles:
        return None, None
    mol = Chem.MolFromSmiles(raw_smiles, sanitize=True)
    if mol is None or mol.GetNumAtoms() == 0:
        return None, None
    is_connected = len(Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False)) == 1
    # Use one-pass, stereo-stripped GuacaMol identities. A fixed-point check
    # can reject rare structures that alternate equivalent RDKit renderings.
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False), is_connected


def largest_connected_component_smiles(raw_smiles: str):
    """Rewrite a molecule to its largest connected component."""
    if not raw_smiles:
        return None
    mol = Chem.MolFromSmiles(raw_smiles, sanitize=True)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:
        # Equal-size ties preserve RDKit/input fragment order.
        mol = max(frags, key=lambda m: m.GetNumAtoms())
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


# Modes for compute_validity_uniqueness_novelty's `mode` parameter.
MODE_ALL = "all"  # primary/default: disconnected counts as valid
MODE_EXCLUDE_DISCONNECTED = "exclude_disconnected"  # disconnected molecules are invalid
MODE_STANDARDIZE_LARGEST_COMPONENT = (
    "standardize_largest_component"  # rewrite identity to the largest fragment
)


def compute_validity_uniqueness_novelty(raw_generations, train_reference_set, mode=MODE_ALL):
    """Compute validity, uniqueness, novelty, and downstream molecule sets.

    ``MODE_ALL`` accepts parseable disconnected molecules.
    ``MODE_EXCLUDE_DISCONNECTED`` rejects them.
    ``MODE_STANDARDIZE_LARGEST_COMPONENT`` rewrites them to one fragment.
    """
    n = len(raw_generations)
    valid_canonical = []
    n_disconnected = 0
    for raw in raw_generations:
        if mode == MODE_STANDARDIZE_LARGEST_COMPONENT:
            canon = largest_connected_component_smiles(raw)
            if canon is not None:
                valid_canonical.append(canon)
            continue
        canon, is_connected = parse_valid_smiles(raw)
        if canon is None:
            continue
        if not is_connected:
            n_disconnected += 1
            if mode == MODE_EXCLUDE_DISCONNECTED:
                continue
        valid_canonical.append(canon)

    n_valid = len(valid_canonical)
    validity = n_valid / n if n else 0.0
    # Connectivity rate is defined over valid outputs.
    disconnected_rate = (n_disconnected / n_valid) if (mode == MODE_ALL and n_valid) else None

    unique_canonical = list(dict.fromkeys(valid_canonical))  # preserves first-seen order
    n_unique = len(unique_canonical)
    uniqueness = n_unique / n_valid if n_valid else 0.0

    novel_canonical = [s for s in unique_canonical if s not in train_reference_set]
    n_novel = len(novel_canonical)
    novelty = n_novel / n_unique if n_unique else 0.0

    return {
        "n": n,
        "n_valid": n_valid,
        "n_unique": n_unique,
        "n_novel": n_novel,
        "n_disconnected": n_disconnected,
        "disconnected_rate": disconnected_rate,
        "validity": validity,
        "uniqueness": uniqueness,
        "novelty": novelty,
        "unique_canonical_smiles": unique_canonical,
        "novel_canonical_smiles": novel_canonical,
    }


def compute_yield(vun_result, per_n=10000):
    """yield = n * validity * uniqueness * novelty == n_novel, rescaled to
    a per-`per_n`-samples rate so pools of different size n are comparable."""
    n = vun_result["n"]
    n_novel = vun_result["n_novel"]
    return n_novel * (per_n / n) if n else 0.0


def _morgan_fp(mol):
    return AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, nBits=FP_NBITS)


def _is_genuine_against_train(smi, train_mols_fps, threshold):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return 0
    fp = _morgan_fp(mol)
    nn_sim = 0.0
    chunk_size = 200_000
    for start in range(0, len(train_mols_fps), chunk_size):
        chunk = train_mols_fps[start : start + chunk_size]
        sims = DataStructs.BulkTanimotoSimilarity(fp, chunk)
        if sims:
            nn_sim = max(nn_sim, max(sims))
        # The published classification only asks whether the global
        # nearest-neighbor similarity is below ``threshold``. Once a
        # qualifying neighbor is found, later chunks cannot make this
        # molecule genuine again.
        if nn_sim >= threshold:
            return 0
    return int(nn_sim < threshold)


def _initialize_genuine_worker(train_mols_fps, threshold):
    global _GENUINE_WORKER_TRAIN_FPS, _GENUINE_WORKER_THRESHOLD
    _GENUINE_WORKER_TRAIN_FPS = train_mols_fps
    _GENUINE_WORKER_THRESHOLD = threshold


def _classify_genuine_worker(smi):
    return _is_genuine_against_train(smi, _GENUINE_WORKER_TRAIN_FPS, _GENUINE_WORKER_THRESHOLD)


def compute_genuine_yield(
    novel_canonical_smiles,
    train_mols_fps,
    n_total,
    per_n=10000,
    threshold=GENUINE_YIELD_TANIMOTO_THRESHOLD,
):
    """Compute exact nearest-neighbor genuine yield.

    A molecule is genuine when its maximum train-set Morgan-fingerprint
    Tanimoto similarity is strictly below ``threshold``. The function never
    subsamples ``train_mols_fps``; a full GuacaMol train set can require about
    1.2e10 comparisons for 10,000 novel molecules.
    """
    workers = int(os.environ.get("BART_COMP_GENUINE_YIELD_WORKERS", "1"))
    if workers < 1:
        raise ValueError("BART_COMP_GENUINE_YIELD_WORKERS must be positive")
    if workers == 1 or len(novel_canonical_smiles) < 2:
        n_genuine = sum(
            _is_genuine_against_train(smi, train_mols_fps, threshold)
            for smi in novel_canonical_smiles
        )
    else:
        if "fork" not in mp.get_all_start_methods():
            raise RuntimeError(
                "parallel exact genuine yield requires the fork start method; "
                "set BART_COMP_GENUINE_YIELD_WORKERS=1 on this platform"
            )
        # Fork shares the read-only fingerprint index through copy-on-write.
        context = mp.get_context("fork")
        with context.Pool(
            processes=workers,
            initializer=_initialize_genuine_worker,
            initargs=(train_mols_fps, threshold),
        ) as pool:
            n_genuine = sum(
                pool.imap_unordered(_classify_genuine_worker, novel_canonical_smiles, chunksize=1)
            )
    return n_genuine * (per_n / n_total) if n_total else 0.0


def build_train_fingerprints(train_canonical_smiles_list, train_sample_size=None, sample_seed=42):
    """Precompute train-set Morgan fingerprints.

    ``train_sample_size=None`` uses the full set. An explicit size selects a
    reproducible random subset and changes the nearest-neighbor reference.
    """
    if train_sample_size is not None:
        import random

        rng = random.Random(sample_seed)
        train_canonical_smiles_list = rng.sample(
            list(train_canonical_smiles_list),
            min(train_sample_size, len(train_canonical_smiles_list)),
        )
        print(
            f"[build_train_fingerprints] using an EXPLICIT {len(train_canonical_smiles_list):,}-molecule "
            f"TRAIN subsample (seed={sample_seed}), NOT the full TRAIN set -- make sure this is recorded."
        )
    fps = []
    for smi in train_canonical_smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fps.append(_morgan_fp(mol))
    return fps


def compute_intdiv_mol(canonical_smiles):
    """MOSES IntDiv (p=1) over the supplied molecule population.

    MOSES defines this as ``1 - sum(sim(x,y)) / |A|^2`` over ordered
    pairs in A x A, including diagonal self-pairs. We compute the same
    value from each unordered off-diagonal pair once, then add the |A|
    unit-similarity diagonal terms. Duplicate frequency is preserved.

    Similarities are accumulated without materializing the pairwise matrix.
    """
    mols = [Chem.MolFromSmiles(s) for s in canonical_smiles]
    mols = [m for m in mols if m is not None]
    m = len(mols)
    if m < 2:
        return None  # undefined / not meaningful for <2 molecules
    fps = [_morgan_fp(mol) for mol in mols]
    sim_sum = 0.0
    sim_count = 0
    for i in range(m):
        batch_sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        if batch_sims:
            sim_sum += sum(batch_sims)
            sim_count += len(batch_sims)
    mean_sim_all_pairs = (2.0 * sim_sum + m) / (m * m)
    return 1.0 - mean_sim_all_pairs


def compute_intdiv_scaf(canonical_smiles):
    """IntDiv_scaf = same quantity, computed over Bemis-Murcko scaffolds.
    Acyclic molecules (no ring system -> empty scaffold) are excluded,
    matching the reference methodology.

    Scaffold frequency is preserved: multiple molecules sharing a scaffold
    contribute multiple entries. Acyclic molecules are excluded.
    """
    scaffold_smiles = []
    for s in canonical_smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        try:
            scaf = MurckoScaffold.GetScaffoldForMol(mol)
        except Chem.rdchem.AtomValenceException:
            continue  # rare: scaffold extraction yields an invalid-valence fragment
        if scaf is None or scaf.GetNumAtoms() == 0:
            continue  # acyclic, excluded
        scaffold_smiles.append(Chem.MolToSmiles(scaf, canonical=True))
    return compute_intdiv_mol(scaffold_smiles)


_CHEMNET_MODEL = None  # lazy-loaded singleton; loading it is slow, do it once per process
_TEST_REFERENCE_STATS_CACHE = {}  # keyed by id(test_reference_smiles_list) -- see compute_raw_fcd
# Overridable via env var for an alternate-pool-size run (e.g. a 25,000-
# molecule FCD/KL window to test whether a bigger pool improves fidelity),
# without changing the default 10,000-window production behavior.
FCD_SAMPLE_SIZE = int(
    os.environ.get("BART_COMP_FCD_SAMPLE_SIZE", 10000)
)  # explicit, fixed window size for BOTH generated and reference pools


def _get_chemnet():
    global _CHEMNET_MODEL
    if _CHEMNET_MODEL is None:
        import fcd

        _CHEMNET_MODEL = fcd.load_ref_model()
    return _CHEMNET_MODEL


def _chemnet_stats(smiles_list):
    import fcd

    chemnet = _get_chemnet()
    std = fcd.canonical_smiles(smiles_list)
    std = [s for s in std if s is not None]
    act = fcd.get_predictions(chemnet, std)
    mu = np.mean(act, axis=0)
    cov = np.cov(act.T)
    return mu, cov, len(std)


def compute_raw_fcd(generated_smiles_list, test_reference_smiles_list):
    """Compute raw FCD against up to 10,000 TEST molecules.

    Reference ChemNet statistics are cached. Degenerate generated populations
    return ``None`` with their observed sample sizes.
    """
    gen_window = generated_smiles_list[:FCD_SAMPLE_SIZE]
    n_gen_used = len(gen_window)
    if n_gen_used < 2:
        print(
            f"[compute_raw_fcd] SKIPPED: only {n_gen_used} generated molecule(s) -- "
            f"FCD undefined for a population this small."
        )
        return None, n_gen_used, None

    cache_key = id(test_reference_smiles_list)
    if cache_key not in _TEST_REFERENCE_STATS_CACHE:
        ref_window = test_reference_smiles_list[:FCD_SAMPLE_SIZE]
        _TEST_REFERENCE_STATS_CACHE[cache_key] = _chemnet_stats(ref_window)
    mu_ref, cov_ref, n_ref_used = _TEST_REFERENCE_STATS_CACHE[cache_key]

    import fcd

    try:
        mu_gen, cov_gen, n_gen_used = _chemnet_stats(gen_window)
        fcd_value = fcd.calculate_frechet_distance(mu_gen, cov_gen, mu_ref, cov_ref)
    except Exception as e:
        print(f"[compute_raw_fcd] FAILED on a population of {n_gen_used}: {type(e).__name__}: {e}")
        return None, n_gen_used, n_ref_used
    return fcd_value, n_gen_used, n_ref_used


_PC_DESCRIPTORS = [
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


KL_SAMPLE_SIZE = int(
    os.environ.get("BART_COMP_KL_SAMPLE_SIZE", 10000)
)  # explicit, fixed window size for the generated pool (matches FCD_SAMPLE_SIZE)
_TRAIN_KL_STATS_CACHE = (
    {}
)  # keyed by id(train_reference_smiles_list) -- see compute_kl_divergence_score


def compute_kl_divergence_score(generated_smiles_list, train_reference_smiles_list):
    """GuacaMol official KL-divergence score. Same call pattern as
    FM/scripts/independent_verify_kl.py -- official guacamol.utils.chemistry
    functions (continuous_kldiv / discrete_kldiv / calculate_pc_descriptors /
    calculate_internal_pairwise_similarities), not a reimplementation.
    `train_reference_smiles_list` MUST be the SAME fixed TRAIN
    random-subset used for every model's comparison (build once with
    guacamol.utils.data.get_random_subset(train_list, 10000, seed=42)
    in run_all_metrics.py and reuse -- do not resample a fresh TRAIN
    subset per model, or the KL scores become incomparable).

    Generated samples are limited to ``KL_SAMPLE_SIZE``. Train statistics are
    cached by list identity. Degenerate populations return ``None`` with the
    observed sample counts.
    """
    from guacamol.utils.chemistry import (
        canonicalize_list,
        calculate_pc_descriptors,
        continuous_kldiv,
        discrete_kldiv,
        calculate_internal_pairwise_similarities,
    )

    cache_key = id(train_reference_smiles_list)
    if cache_key not in _TRAIN_KL_STATS_CACHE:
        train_molecules = canonicalize_list(
            train_reference_smiles_list, include_stereocenters=False
        )
        d_train = calculate_pc_descriptors(train_molecules, _PC_DESCRIPTORS)
        train_sim = calculate_internal_pairwise_similarities(train_molecules).max(axis=1)
        _TRAIN_KL_STATS_CACHE[cache_key] = (d_train, train_sim, len(train_molecules))
    d_train, train_sim, n_train_used = _TRAIN_KL_STATS_CACHE[cache_key]

    gen_window = generated_smiles_list[:KL_SAMPLE_SIZE]
    n_gen_window = len(gen_window)
    if n_gen_window < 2:
        print(
            f"[compute_kl_divergence_score] SKIPPED: only {n_gen_window} generated molecule(s) -- "
            f"KL undefined for a population this small."
        )
        return None, n_gen_window, n_train_used

    # canonicalization can itself shrink the population (stereoisomers
    # collapsing under include_stereocenters=False) -- track the actual
    # post-canonicalization count separately for accurate error reporting
    n_gen_actual = n_gen_window
    try:
        gen_molecules = canonicalize_list(gen_window, include_stereocenters=False)
        n_gen_actual = len(gen_molecules)
        d_gen = calculate_pc_descriptors(gen_molecules, _PC_DESCRIPTORS)

        kldivs = {}
        for i in range(4):
            kldivs[_PC_DESCRIPTORS[i]] = continuous_kldiv(
                X_baseline=d_train[:, i], X_sampled=d_gen[:, i]
            )
        for i in range(4, 9):
            kldivs[_PC_DESCRIPTORS[i]] = discrete_kldiv(
                X_baseline=d_train[:, i], X_sampled=d_gen[:, i]
            )

        gen_sim = calculate_internal_pairwise_similarities(gen_molecules).max(axis=1)
        kldivs["internal_similarity"] = continuous_kldiv(X_baseline=train_sim, X_sampled=gen_sim)

        partial_scores = [np.exp(-v) for v in kldivs.values()]
        return float(np.mean(partial_scores)), n_gen_actual, n_train_used
    except Exception as e:
        print(
            f"[compute_kl_divergence_score] FAILED on a population of {n_gen_actual} "
            f"(post-canonicalization; {n_gen_window} before): {type(e).__name__}: {e}"
        )
        return None, n_gen_actual, n_train_used


def score_one_generation_set(
    raw_generations,
    train_reference_set,
    train_fps,
    test_reference_smiles_list,
    train_smiles_for_kl,
    per_n=10000,
):
    """Score one generation seed over its valid-unique population."""
    vun = compute_validity_uniqueness_novelty(raw_generations, train_reference_set)
    y = compute_yield(vun, per_n=per_n)
    gy = compute_genuine_yield(vun["novel_canonical_smiles"], train_fps, vun["n"], per_n=per_n)
    intdiv_mol = compute_intdiv_mol(vun["novel_canonical_smiles"])
    intdiv_scaf = compute_intdiv_scaf(vun["novel_canonical_smiles"])
    raw_fcd, n_fcd_gen, n_fcd_ref = compute_raw_fcd(
        vun["unique_canonical_smiles"], test_reference_smiles_list
    )
    kl, n_kl_gen, n_kl_train = compute_kl_divergence_score(
        vun["unique_canonical_smiles"], train_smiles_for_kl
    )
    return {
        "n": vun["n"],
        "validity": vun["validity"],
        "uniqueness": vun["uniqueness"],
        "novelty": vun["novelty"],
        "disconnected_rate": vun["disconnected_rate"],
        "yield_per_10k": y,
        "genuine_yield_per_10k": gy,
        "intdiv_mol": intdiv_mol,
        "intdiv_scaf": intdiv_scaf,
        "raw_fcd": raw_fcd,
        "n_fcd_gen_used": n_fcd_gen,
        "n_fcd_ref_used": n_fcd_ref,
        "kl_divergence_score": kl,
        "n_kl_gen_used": n_kl_gen,
        "n_kl_train_used": n_kl_train,
    }
