"""Score withheld BRICS fragments against greedy reconstruction outputs.

Reads the saved per-case reconstructions. Does not regenerate molecules.
A fragment matches when its canonical form, with attachment points kept and
their SAFE ring numbers removed, occurs among the BRICS fragments of the
decoded largest component.
"""

import sys

sys.path = [path for path in sys.path if ".local" not in path]

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

import safe as sf

RDLogger.DisableLog("rdApp.*")

CONVERTER = sf.SAFEConverter(slicer="brics", ignore_stereo=True)
MORGAN_RADIUS = 2
MORGAN_BITS = 2048


def fragment_molecule(fragment):
    """Return the fragment with unmatched SAFE ring numbers as dummy atoms."""
    completed = CONVERTER._ensure_valid(fragment)
    molecule = Chem.MolFromSmiles(completed)
    if molecule is None:
        return None
    for atom in molecule.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomMapNum(0)
            atom.SetIsotope(0)
    return molecule


def fragment_key(fragment):
    """Canonical fragment identity, independent of attachment-point numbers."""
    molecule = fragment_molecule(fragment)
    if molecule is None:
        return None
    return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)


def fingerprint(molecule):
    """Morgan fingerprint used for the fragment Tanimoto, radius 2 and 2048 bits."""
    return AllChem.GetMorganFingerprintAsBitVect(molecule, MORGAN_RADIUS, nBits=MORGAN_BITS)


def masked_fragments(original_safe, corrupted_encoder):
    """SAFE fragments replaced by one mask token, in their original order."""
    original = [piece for piece in original_safe.split(".") if piece]
    corrupted = corrupted_encoder.replace("[CLS]", "").replace("[SEP]", "").replace(" ", "")
    pieces = [piece for piece in corrupted.split(".") if piece]
    if corrupted == "[MASK]":
        return original
    if len(pieces) != len(original):
        raise ValueError(
            f"masked input has {len(pieces)} fragments and the original has {len(original)}"
        )
    return [original[index] for index, piece in enumerate(pieces) if piece == "[MASK]"]


def brics_fragments(smiles):
    """Slice one molecule with the training BRICS SAFE encoder."""
    try:
        encoded = sf.encode(smiles, slicer="brics", canonical=True, ignore_stereo=True)
    except (sf.SAFEFragmentationError, sf.SAFEEncodeError):
        return [smiles]
    fragments = [piece for piece in encoded.split(".") if piece]
    return fragments or [smiles]


def score_case(record, cache):
    """Return this case's recovery rate and one max Tanimoto per withheld fragment."""
    withheld = masked_fragments(record["original_safe"], record["corrupted_encoder"])
    if not withheld:
        raise ValueError(f"case {record['idx']} has no withheld fragment")
    valid = bool(record.get("lcc_valid")) and bool(record.get("generated_lcc_smiles"))
    # Invalid largest components score zero and still count in the 500-case mean.
    if not valid:
        return {
            "n_masked": len(withheld),
            "recovery": 0.0,
            "fragment_tanimotos": [0.0] * len(withheld),
            "valid": False,
        }
    decoded_smiles = record["generated_lcc_smiles"]
    decoded_keys = cache["keys"].get(decoded_smiles)
    decoded_fps = cache["fps"].get(decoded_smiles)
    if decoded_keys is None:
        fragments = brics_fragments(decoded_smiles)
        molecules = []
        keys = []
        for fragment in fragments:
            molecule = fragment_molecule(fragment)
            key = (
                Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)
                if molecule is not None
                else None
            )
            if molecule is not None and key is not None:
                molecules.append(molecule)
                keys.append(key)
        decoded_keys = set(keys)
        decoded_fps = [fingerprint(molecule) for molecule in molecules]
        cache["keys"][decoded_smiles] = decoded_keys
        cache["fps"][decoded_smiles] = decoded_fps
    recovered = 0
    similarities = []
    for fragment in withheld:
        key = cache["fragment_keys"].get(fragment)
        molecule = cache["fragment_mols"].get(fragment)
        if fragment not in cache["fragment_keys"]:
            molecule = fragment_molecule(fragment)
            key = (
                Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)
                if molecule is not None
                else None
            )
            cache["fragment_keys"][fragment] = key
            cache["fragment_mols"][fragment] = molecule
        if key is None or molecule is None:
            raise ValueError(f"withheld fragment {fragment!r} did not parse")
        if key in decoded_keys:
            recovered += 1
        if not decoded_fps:
            similarities.append(0.0)
            continue
        query = cache["query_fps"].get(key)
        if query is None:
            query = fingerprint(molecule)
            cache["query_fps"][key] = query
        similarities.append(
            max(DataStructs.TanimotoSimilarity(query, other) for other in decoded_fps)
        )
    return {
        "n_masked": len(withheld),
        "recovery": recovered / len(withheld),
        "fragment_tanimotos": similarities,
        "valid": True,
    }


def summarize(records):
    """Average recovery over cases and fragment Tanimoto over withheld fragments."""
    grouped = {}
    for record in records:
        grouped.setdefault(float(record["mask_fraction"]), []).append(record)
    rows = []
    for mask_fraction in sorted(grouped):
        cases = grouped[mask_fraction]
        if len(cases) != 500:
            raise ValueError(f"mask_fraction {mask_fraction} has {len(cases)} cases, expected 500")
        cache = {"keys": {}, "fps": {}, "fragment_keys": {}, "fragment_mols": {}, "query_fps": {}}
        scored = [score_case(record, cache) for record in cases]
        recovery = float(np.mean([item["recovery"] for item in scored]))
        tanimotos = [value for item in scored for value in item["fragment_tanimotos"]]
        exact = float(np.mean([bool(record["raw_exact_safe_match"]) for record in cases]))
        graph = float(np.mean([bool(record["lcc_graph_equivalent"]) for record in cases]))
        for record, item in zip(cases, scored):
            if record["lcc_graph_equivalent"] and item["recovery"] < 1.0:
                raise ValueError(
                    f"graph-equivalent case {record['idx']} at mask_fraction {mask_fraction} "
                    f"has fragment recovery {item['recovery']}"
                )
        if recovery + 1e-12 < graph:
            raise ValueError(
                f"mask_fraction {mask_fraction} fragment recovery {recovery} is below "
                f"graph-equivalent recovery {graph}"
            )
        rows.append(
            {
                "mask_fraction": mask_fraction,
                "n_cases": len(cases),
                "masked_fragment_recovery": recovery,
                "fragment_tanimoto": float(np.mean(tanimotos)),
                "mean_masked_fragments_per_case": float(
                    np.mean([item["n_masked"] for item in scored])
                ),
                "n_masked_fragments": int(sum(item["n_masked"] for item in scored)),
                "n_invalid": int(sum(not item["valid"] for item in scored)),
                "whole_molecule_exact_safe": exact,
                "whole_molecule_graph_equivalent": graph,
                "fragment_recovery_ge_graph_equivalent": True,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-case", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.per_case.read_text().splitlines() if line.strip()]
    rows = summarize(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "table3_fragment_recovery.csv"
    columns = list(rows[0])
    lines = [",".join(columns)]
    for row in rows:
        lines.append(",".join(str(row[column]) for column in columns))
    csv_path.write_text("\n".join(lines) + "\n")
    (args.output_dir / "table3_fragment_recovery.json").write_text(
        json.dumps(
            {
                "source": str(args.per_case),
                "n_records": len(records),
                "attachment_identity": (
                    "unmatched SAFE ring numbers become unlabeled dummy atoms; "
                    "canonical SMILES ignores their original numbers"
                ),
                "decoded_population": "BRICS fragments of the decoded largest component",
                "recovery_denominator": "all 500 cases; invalid largest components score 0",
                "tanimoto": (
                    "maximum Morgan Tanimoto, radius 2 and 2048 bits, from each withheld "
                    "fragment to the decoded fragments; mean over all withheld fragments; "
                    "invalid outputs contribute 0"
                ),
                "levels": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {csv_path}")
    for row in rows:
        print(
            f"mask_fraction={row['mask_fraction']:.2f}  "
            f"recovery={row['masked_fragment_recovery']:.6f}  "
            f"fragment_tanimoto={row['fragment_tanimoto']:.6f}  "
            f"mean_masked={row['mean_masked_fragments_per_case']:.4f}  "
            f"graph_equivalent={row['whole_molecule_graph_equivalent']:.4f}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
