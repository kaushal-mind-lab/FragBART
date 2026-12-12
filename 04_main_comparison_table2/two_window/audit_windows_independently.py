"""Independently rebuild windows and all-valid scaffold references.

The audit isolates components by atom removal and enumerates scaffold pairs,
keeping its implementation independent of production helpers.
"""

import argparse
import ast
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import re
import sys

sys.path = [p for p in sys.path if ".local" not in p]
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
COMP = HERE.parent
TRAIN = None


def digest(values):
    h = hashlib.sha256()
    for value in values:
        h.update(str(value).encode())
        h.update(b"\n")
    return h.hexdigest()


@lru_cache(maxsize=262144)
def independent_identity(raw, representation, bracket=False):
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        if representation == "selfies":
            import selfies

            raw = selfies.decoder(raw.replace(" ", ""))
        elif representation == "safe":
            from safe import SAFEConverter

            if bracket:
                source = (
                    COMP / "external/genmol_official/src/genmol/utils/bracket_safe_converter.py"
                )
                node = next(
                    n
                    for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "bracketsafe2safe"
                )
                namespace = {"re": re}
                exec(
                    compile(
                        ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                        str(source),
                        "exec",
                    ),
                    namespace,
                )
                raw = namespace["bracketsafe2safe"](raw)
            raw = SAFEConverter()._ensure_valid(raw)
        graph = Chem.MolFromSmiles(raw, sanitize=False)
        if graph is None or graph.GetNumAtoms() == 0:
            return None
        components = Chem.GetMolFrags(graph, asMols=False)
        chosen = max(
            components,
            key=lambda indices: sum(graph.GetAtomWithIdx(i).GetAtomicNum() > 0 for i in indices),
        )
        if not any(graph.GetAtomWithIdx(i).GetAtomicNum() > 0 for i in chosen):
            return None
        keep = set(chosen)
        edited = Chem.RWMol(graph)
        for index in range(graph.GetNumAtoms() - 1, -1, -1):
            if index not in keep:
                edited.RemoveAtom(index)
        molecule = edited.GetMol()
        if representation == "safe":
            import datamol as dm

            molecule.UpdatePropertyCache(strict=False)
            try:
                query = Chem.MolFromSmarts("[$([#0]!-!:*);$([#0;D1])]")
                replaced = Chem.ReplaceSubstructs(molecule, query, Chem.MolFromSmiles("C"), True)[0]
                molecule = dm.remove_dummies(replaced)
            except Exception:
                pass
        Chem.SanitizeMol(molecule)
        molecule = Chem.RemoveHs(molecule)
        if not any(atom.GetAtomicNum() > 0 for atom in molecule.GetAtoms()):
            return None
        return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)
    except Exception:
        return None


def audit_entry(entry):
    RDLogger.DisableLog("rdApp.*")
    saved = json.loads(Path(entry["counts_path"]).read_text())
    raw = pd.read_parquet(entry["raw_pool_path"], columns=[entry["raw_column"]])[
        entry["raw_column"]
    ].tolist()
    assert len(raw) >= 20000
    cascade, distribution, ci, di = [], [], [], []
    for index, value in enumerate(raw):
        canonical = independent_identity(
            value, entry["representation"], saved.get("bracket_safe", False)
        )
        if canonical is not None:
            if index < 10000:
                cascade.append(canonical)
                ci.append(index)
            if len(distribution) < 10000:
                distribution.append(canonical)
                di.append(index)
        if index >= 9999 and len(distribution) == 10000:
            break
    assert len(distribution) == 10000
    unique = list(dict.fromkeys(cascade))
    novel = [s for s in unique if s not in TRAIN]
    counts = {
        "n_valid": len(cascade),
        "n_unique_valid": len(unique),
        "n_novel_unique": len(novel),
        "n_invalid_attempts": 10000 - len(cascade),
        "n_duplicate_valid": len(cascade) - len(unique),
        "train_recovery_count_per_10k": len(unique) - len(novel),
        "yield_per_10k": len(novel),
        "distribution_end_attempt": di[-1] + 1,
        "n_distribution_valid": 10000,
    }
    for key, value in counts.items():
        assert saved[key] == value, (entry["entry_id"], key, saved[key], value)
    assert (
        sum(
            counts[k]
            for k in (
                "n_invalid_attempts",
                "n_duplicate_valid",
                "train_recovery_count_per_10k",
                "yield_per_10k",
            )
        )
        == 10000
    )
    assert saved["cascade_valid_sha256"] == digest(cascade) and saved[
        "distribution_valid_sha256"
    ] == digest(distribution)
    windows = pd.read_parquet(entry["windows_path"])
    for name, values, indices in (
        ("cascade_valid", cascade, ci),
        ("distribution_valid", distribution, di),
    ):
        part = windows.loc[windows.window.eq(name)].sort_values("window_position")
        assert (
            part.canonical_smiles.tolist() == values and part.raw_attempt_index.tolist() == indices
        )
    rings = []
    for smi in cascade:
        scaf = MurckoScaffold.GetScaffoldForMol(Chem.MolFromSmiles(smi))
        if scaf.GetNumAtoms() > 0:
            rings.append(Chem.MolToSmiles(scaf, canonical=True))
    sys.path.insert(0, str(COMP / "common"))
    from metrics import compute_intdiv_mol

    ring_diversity = compute_intdiv_mol(rings) if len(rings) > 1 else 0.0
    empty = len(cascade) - len(rings)
    expected = (
        (len(rings) ** 2 * ring_diversity + 2 * empty * len(rings)) / (len(cascade) ** 2)
        if cascade
        else None
    )
    return {
        "entry_id": entry["entry_id"],
        "raw_population_rebuilt_independently": True,
        "cascade_counts_and_indices_match": True,
        "distribution_exact_first10000_valid_match": True,
        "n_valid": len(cascade),
        "n_empty_scaffold": empty,
        "n_nonempty_scaffold": len(rings),
        "full_pair_enumeration_nonempty_scaffold_diversity": ring_diversity,
        "independent_inclusive_scaffold_diversity": expected,
        **counts,
    }


def main():
    global TRAIN
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--allow-incomplete", action="store_true")
    args = p.parse_args()
    RDLogger.DisableLog("rdApp.*")
    train = (
        pd.read_parquet(COMP / "data/train.parquet", columns=["canonical_smiles"])
        .canonical_smiles.astype(str)
        .tolist()
    )
    assert (
        len(train) == 1227883
        and digest(train) == "5747fd76e1becfa6c6877061325ae19daf918cb82349b0acfe3fdba9b11a1764"
    )
    TRAIN = set(train)
    registry = json.loads((HERE / "experiment_registry.json").read_text())["entries"]
    references = HERE / "verification/independent_window_references"
    references.mkdir(parents=True, exist_ok=True)
    pending = [
        e
        for e in registry
        if Path(e["counts_path"]).exists() and not (references / (e["entry_id"] + ".json")).exists()
    ]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for row in pool.imap_unordered(audit_entry, pending, chunksize=1):
            (references / (row["entry_id"] + ".json")).write_text(json.dumps(row, indent=2) + "\n")
            print("PASS independent windows/scaffold reference " + row["entry_id"], flush=True)
    checked = []
    missing = []
    for entry in registry:
        path = references / (entry["entry_id"] + ".json")
        if not path.exists() or not Path(entry["metrics_path"]).exists():
            missing.append(entry["entry_id"])
            continue
        reference = json.loads(path.read_text())
        actual = json.loads(Path(entry["metrics_path"]).read_text())
        for key in ("n_valid", "n_empty_scaffold", "n_nonempty_scaffold"):
            assert actual[key] == reference[key], (entry["entry_id"], key)
        assert actual["n_scaffold_observations"] == reference["n_valid"]
        assert np.isclose(
            actual["intdiv_scaf"],
            reference["independent_inclusive_scaffold_diversity"],
            rtol=0,
            atol=2e-11,
        ), entry["entry_id"]
        assert actual["n_fcd_gen_used"] == actual["n_kl_gen_used"] == 10000
        checked.append(entry["entry_id"])
    if not args.allow_incomplete:
        assert not missing, missing
    out = {
        "complete": not missing,
        "expected_entries": len(registry),
        "independent_window_references": len(list(references.glob("*.json"))),
        "metric_rows_checked": len(checked),
        "scaffold_convention": "empty-empty distance0; empty-ring distance1; ordinary Morgan otherwise",
        "all_checked_rows_passed": True,
        "checked_entries": checked,
        "missing": missing,
    }
    (HERE / "verification/independent_window_and_scaffold_audit.json").write_text(
        json.dumps(out, indent=2) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in out.items() if k not in ("checked_entries", "missing")}, indent=2
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
