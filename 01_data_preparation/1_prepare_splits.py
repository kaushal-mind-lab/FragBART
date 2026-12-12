"""Build disjoint GuacaMol splits using non-isomeric canonical SMILES."""

import os
import json
import time
import hashlib
from pathlib import Path
from collections import defaultdict

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

DATA_ROOT = Path(os.environ["FRAGBART_DATA_ROOT"])
FM_ROOT = DATA_ROOT / "FM"
RAW_DIR = FM_ROOT / "data" / "raw"
OUTPUT_DIR = FM_ROOT / "data" / "splits"


def time_elapsed(t0):
    s = int(time.time() - t0)
    return f"{s//3600:02d}h {(s%3600)//60:02d}m {s%60:02d}s"


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonicalize(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def main():
    t0 = time.time()
    print("=" * 60)
    print("FM stage 1 -- split construction with cross-split identity audit")
    print("=" * 60, flush=True)

    verification_path = RAW_DIR / "raw_data_verification.json"
    if not verification_path.is_file():
        raise RuntimeError(
            f"{verification_path} not found -- run 0_verify_raw_data.py first. "
            f"This stage refuses to read unverified raw data."
        )
    with open(verification_path) as f:
        raw_verification = json.load(f)
    for split_name in ("train", "valid", "test"):
        assert raw_verification[split_name]["verified"], f"{split_name} raw file was not verified"

    source_files = {s: RAW_DIR / f"guacamol_v1_{s}.smiles" for s in ("train", "valid", "test")}

    # Close the time-of-check/time-of-use gap in stage 0 verification.
    for split_name, path in source_files.items():
        if not path.is_file():
            raise RuntimeError(f"{path} not found -- run 0_verify_raw_data.py first")
        current_sha256 = sha256_of_file(path)
        expected_sha256 = raw_verification[split_name]["sha256"]
        if current_sha256 != expected_sha256:
            raise RuntimeError(
                f"[{split_name}] RAW FILE FINGERPRINT MISMATCH: {path} currently hashes to "
                f"{current_sha256}, but 0_verify_raw_data.py recorded {expected_sha256} at copy time. "
                f"The file has changed since it was verified -- re-run 0_verify_raw_data.py."
            )
    print(
        "[Verified] all 3 raw files' current bytes match stage 0's recorded fingerprints.",
        flush=True,
    )

    # Canonicalize all source rows.
    occurrences = defaultdict(list)
    n_raw, n_rdkit_invalid = {}, {}

    for split_name, path in source_files.items():
        print(f"\n[{split_name}] reading {path}", flush=True)
        n_total, n_invalid = 0, 0
        with open(path) as f:
            for line in f:
                smi = line.strip()
                if not smi:
                    continue
                n_total += 1
                canon = canonicalize(smi)
                if canon is None:
                    n_invalid += 1
                    continue
                occurrences[canon].append((split_name, smi))
        n_raw[split_name] = n_total
        n_rdkit_invalid[split_name] = n_invalid
        print(f"  {n_total:,} raw rows, {n_invalid:,} failed RDKit parsing", flush=True)

    # Classify canonical identities.
    final_split_smiles = {"train": [], "valid": [], "test": []}
    n_quarantined_within_split = {"train": 0, "valid": 0, "test": 0}
    n_quarantined_cross_split = 0
    cross_split_pairs_seen = defaultdict(int)

    for canon, occ_list in occurrences.items():
        splits_hit = {s for s, _ in occ_list}
        if len(occ_list) == 1:
            final_split_smiles[occ_list[0][0]].append(canon)
        elif len(splits_hit) == 1:
            only_split = next(iter(splits_hit))
            n_quarantined_within_split[only_split] += 1
        else:
            n_quarantined_cross_split += 1
            cross_split_pairs_seen[tuple(sorted(splits_hit))] += 1

    print("\n[Classification]")
    print(f"  unique canonical SMILES seen overall: {len(occurrences):,}")
    for split_name in ("train", "valid", "test"):
        print(
            f"  {split_name}: kept unambiguous = {len(final_split_smiles[split_name]):,}, "
            f"quarantined (within-split duplicate) = {n_quarantined_within_split[split_name]:,}"
        )
    print(
        f"  quarantined (cross-split identity overlap, post-canonicalization): {n_quarantined_cross_split:,}"
    )
    for pair_key, count in sorted(cross_split_pairs_seen.items()):
        print(f"    {'+'.join(pair_key)}: {count:,} molecules")

    # Verify pairwise disjointness.
    train_set = set(final_split_smiles["train"])
    valid_set = set(final_split_smiles["valid"])
    test_set = set(final_split_smiles["test"])
    overlap_tv = train_set & valid_set
    overlap_tt = train_set & test_set
    overlap_vt = valid_set & test_set
    assert (
        len(overlap_tv) == 0
    ), f"BUG: train/valid still overlap by {len(overlap_tv)} after quarantine"
    assert (
        len(overlap_tt) == 0
    ), f"BUG: train/test still overlap by {len(overlap_tt)} after quarantine"
    assert (
        len(overlap_vt) == 0
    ), f"BUG: valid/test still overlap by {len(overlap_vt)} after quarantine"
    print(
        f"\n[Verified] train/valid/test canonical SMILES are pairwise disjoint "
        f"({len(train_set)}/{len(valid_set)}/{len(test_set)} final sizes) -- checked, not assumed."
    )

    # Write final splits.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split_name in ("train", "valid", "test"):
        out_path = OUTPUT_DIR / f"guacamol_v1_{split_name}.smiles"
        with open(out_path, "w") as f:
            for smi in final_split_smiles[split_name]:
                f.write(smi + "\n")
        print(
            f"[Saved] {split_name}: {len(final_split_smiles[split_name]):,} molecules -> {out_path}"
        )

    audit = {
        "raw_verification_used": {
            k: raw_verification[k]["sha256"] for k in ("train", "valid", "test")
        },
        "n_raw_rows": n_raw,
        "n_rdkit_invalid": n_rdkit_invalid,
        "n_unique_canonical_seen_overall": len(occurrences),
        "n_quarantined_within_split_duplicate": n_quarantined_within_split,
        "n_quarantined_cross_split_identity_overlap": n_quarantined_cross_split,
        "cross_split_overlap_breakdown": {
            "+".join(k): v for k, v in cross_split_pairs_seen.items()
        },
        "n_final": {k: len(v) for k, v in final_split_smiles.items()},
        "disjointness_check": {
            "train_valid_overlap": len(overlap_tv),
            "train_test_overlap": len(overlap_tt),
            "valid_test_overlap": len(overlap_vt),
            "verified_pairwise_disjoint": True,
        },
        "note": "Cross-split identity overlap is measured AFTER this project's own canonicalization "
        "and stereochemistry-removal policy, not a claim that the official GuacaMol release "
        "itself is internally inconsistent under its own identity convention.",
        "elapsed": time_elapsed(t0),
    }
    audit_path = OUTPUT_DIR / "splits_audit.json"
    with open(audit_path, "w") as f:
        json.dump(audit, f, indent=2)
    print(f"\n[Saved] audit report -> {audit_path}")
    print(f"\n[Done] {time_elapsed(t0)}")


if __name__ == "__main__":
    main()
