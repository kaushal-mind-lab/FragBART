"""Audit cross-split identities and fingerprints after SAFE conversion."""

import os
import json
import time
import hashlib
from pathlib import Path

import pandas as pd

DATA_ROOT = Path(os.environ["FRAGBART_DATA_ROOT"])
FM_ROOT = DATA_ROOT / "FM"
SAFE_DIR = FM_ROOT / "data" / "safe"
OUTPUT_PATH = SAFE_DIR / "post_safe_overlap_audit.json"


def time_elapsed(t0):
    s = int(time.time() - t0)
    return f"{s//3600:02d}h {(s%3600)//60:02d}m {s%60:02d}s"


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    print("=" * 60)
    print("FM stage 3 -- post-SAFE cross-split overlap audit")
    print("=" * 60, flush=True)

    dfs = {}
    hash_checks = {}
    for split_name in ("train", "valid", "test"):
        path = SAFE_DIR / f"guacamol_v1_{split_name}__safe_brics_noprefix.parquet"
        stats_path = SAFE_DIR / f"guacamol_v1_{split_name}__safe_brics_noprefix.stats.json"
        if not path.is_file():
            raise RuntimeError(f"{path} not found -- run 2_convert_to_safe.py first")
        if not stats_path.is_file():
            raise RuntimeError(f"{stats_path} not found -- run 2_convert_to_safe.py first")

        # Verify current bytes before stage 5 trusts stage 2's recorded hash.
        with open(stats_path) as f:
            stage02_stats = json.load(f)
        expected_sha = stage02_stats["output_sha256"]
        actual_sha = sha256_of_file(path)
        hash_checks[split_name] = {
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "match": actual_sha == expected_sha,
        }
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"PARQUET FINGERPRINT MISMATCH for {split_name}: {path} currently hashes to {actual_sha}, "
                f"but {stats_path} recorded {expected_sha} at conversion time. The file has changed since "
                f"stage 2 ran -- re-run 2_convert_to_safe.py before proceeding."
            )
        print(
            f"[{split_name}] SHA256 verified against stage 2 record: {actual_sha[:16]}...",
            flush=True,
        )

        dfs[split_name] = pd.read_parquet(path, columns=["safe", "canonical_smiles"])
        print(f"[{split_name}] {len(dfs[split_name]):,} rows loaded from {path}", flush=True)

    canon_sets = {s: set(dfs[s]["canonical_smiles"]) for s in dfs}
    safe_sets = {s: set(dfs[s]["safe"]) for s in dfs}

    pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]
    results = {}
    all_clean = True
    for a, b in pairs:
        canon_overlap = canon_sets[a] & canon_sets[b]
        safe_overlap = safe_sets[a] & safe_sets[b]
        results[f"{a}_{b}"] = {
            "canonical_smiles_overlap": len(canon_overlap),
            "safe_string_overlap": len(safe_overlap),
        }
        print(
            f"  {a} vs {b}: canonical_smiles overlap={len(canon_overlap)}  "
            f"safe_string overlap={len(safe_overlap)}",
            flush=True,
        )
        if canon_overlap or safe_overlap:
            all_clean = False

    # Stage 1 quarantines repeated identities; conversion must preserve uniqueness.
    within_split_dupes = {}
    within_split_clean = True
    for split_name, df in dfs.items():
        n_dup_canon = len(df) - df["canonical_smiles"].nunique()
        n_dup_safe = len(df) - df["safe"].nunique()
        within_split_dupes[split_name] = {
            "n_dup_canonical_smiles": n_dup_canon,
            "n_dup_safe": n_dup_safe,
        }
        print(
            f"  [{split_name}] within-split duplicates: "
            f"canonical={n_dup_canon}  safe={n_dup_safe}",
            flush=True,
        )
        if n_dup_canon != 0 or n_dup_safe != 0:
            within_split_clean = False

    assert all_clean, (
        "POST-SAFE LEAKAGE DETECTED -- cross-split canonical_smiles or safe-string overlap found "
        "after conversion. Do not proceed to training until this is understood and fixed."
    )
    assert within_split_clean, (
        "UNEXPECTED WITHIN-SPLIT DUPLICATES DETECTED after SAFE conversion, despite "
        "1_prepare_splits.py already quarantining every repeated post-policy canonical identity. "
        "This indicates a bug introduced downstream of the quarantine step (e.g. in stage 2's "
        "conversion or parquet-write path) -- investigate before proceeding to training."
    )
    print(
        "\n[Verified] zero cross-split overlap on both canonical_smiles and safe string, "
        "post-conversion -- checked directly, not inherited from the pre-conversion audit."
    )
    print("[Verified] zero within-split duplicates on both canonical_smiles and safe string.")

    audit = {
        "parquet_hash_verification": hash_checks,
        "cross_split_overlap": results,
        "within_split_duplicates": within_split_dupes,
        "all_clean": all_clean,
        "within_split_clean": within_split_clean,
        "n_rows": {s: len(dfs[s]) for s in dfs},
        "elapsed": time_elapsed(t0),
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(audit, f, indent=2)
    print(f"\n[Saved] -> {OUTPUT_PATH}")
    print(f"[Done] {time_elapsed(t0)}")


if __name__ == "__main__":
    main()
