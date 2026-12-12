"""Prepare shared comparison datasets from the FragBART splits."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import hashlib
from pathlib import Path

import pandas as pd
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

DATA_ROOT = os.environ["FRAGBART_DATA_ROOT"]
FM_ROOT = Path(DATA_ROOT + "/FM")
COMP_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = COMP_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = {
    "train": FM_ROOT / "data" / "safe" / "guacamol_v1_train__safe_brics_noprefix.parquet",
    "valid": FM_ROOT / "data" / "safe" / "guacamol_v1_valid__safe_brics_noprefix.parquet",
    "test": FM_ROOT / "data" / "safe" / "guacamol_v1_test__safe_brics_noprefix.parquet",
}

# FragBART accepted 1,227,883 training rows after excluding three SAFE
# sequences over its 200-token limit (rows 160136, 360272, and 650068;
# lengths 240, 225, and 204). Hash-based exclusion reproduces that set.
# The LSTM's native max_len=100 filtering remains model-specific.
FRAGBART_EXCLUDED_CANONICAL_SMILES_SHA256 = {
    "bc3d1c5ded8e1b585b3bee8b99a9647baf1ff91ef403ae04a38cd0cfff806d96",
    "7de03e6fe207a35262b46ff47386221a9329a512b50c472be51f11fef0818015",
    "6a0cd94712a6a7843fdc6745876d14d10f422c36ff5ea9e7d6b0771a8b770699",
}


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    split_smiles_sets = {}
    for split_name, parquet_path in SPLITS.items():
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"{split_name} split not found at {parquet_path} -- fix SPLITS dict, "
                f"do not silently skip this split."
            )
        df_raw = pd.read_parquet(parquet_path, columns=["safe", "canonical_smiles"])
        n_raw = len(df_raw)
        df = df_raw.dropna()
        n_after_dropna = len(df)
        df = df.drop_duplicates(subset=["canonical_smiles"]).reset_index(drop=True)
        n_after_dedup = len(df)

        if split_name == "train":
            smiles_sha256 = (
                df["canonical_smiles"]
                .astype(str)
                .apply(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
            )
            exclude_mask = smiles_sha256.isin(FRAGBART_EXCLUDED_CANONICAL_SMILES_SHA256)
            n_excluded = int(exclude_mask.sum())
            if n_excluded != len(FRAGBART_EXCLUDED_CANONICAL_SMILES_SHA256):
                raise RuntimeError(
                    f"Expected to find exactly {len(FRAGBART_EXCLUDED_CANONICAL_SMILES_SHA256)} "
                    f"FragBART-excluded molecules by SHA-256, found {n_excluded} -- the TRAIN "
                    f"parquet or canonicalization may have changed since these hashes were recorded. "
                    f"Do not proceed with a mismatched exclusion set."
                )
            df = df[~exclude_mask].reset_index(drop=True)
            n_after_dedup = len(df)
            print(
                f"  Excluded {n_excluded} molecules matching FragBART's real checkpoint's "
                f"over-length exclusions (by canonical_smiles SHA-256) -- TRAIN now matches "
                f"FragBART's actual accepted population exactly."
            )

        # Preserve both SAFE and canonical SMILES representations.
        out_path = DATA_DIR / f"{split_name}.parquet"
        df.to_parquet(out_path, compression="zstd", index=False)
        print(
            f"{split_name}: raw={n_raw:,} -> after_dropna={n_after_dropna:,} "
            f"-> after_dedup={n_after_dedup:,} -> {out_path}  sha256={sha256_of_file(out_path)[:16]}..."
        )
        if n_raw != n_after_dedup:
            print(
                f"  [note] {n_raw - n_after_dedup:,} rows removed by dropna+dedup -- "
                f"confirm this matches the known TRAIN/VALID/TEST sizes from FM/manifest.json "
                f"before trusting this split downstream."
            )

        split_smiles_sets[split_name] = set(df["canonical_smiles"].astype(str))

    # Verify identity disjointness after within-split deduplication.
    print("\nCross-split identity overlap check:")
    pairs = [("train", "valid"), ("train", "test"), ("valid", "test")]
    any_overlap = False
    for a, b in pairs:
        overlap = split_smiles_sets[a] & split_smiles_sets[b]
        print(f"  {a} ∩ {b}: {len(overlap):,} molecules")
        if overlap:
            any_overlap = True
    if any_overlap:
        raise RuntimeError(
            "Cross-split overlap detected between TRAIN/VALID/TEST -- this must be "
            "resolved (not silently ignored) before training any model on this data, "
            "since it would let models see held-out molecules during training."
        )
    print("  -> confirmed disjoint.")

    # Novelty and genuine yield use TRAIN only, not TRAIN+VALID.
    train_df = pd.read_parquet(DATA_DIR / "train.parquet", columns=["canonical_smiles"])
    reference_set = set(train_df["canonical_smiles"].astype(str))
    with open(DATA_DIR / "reference_set_train_only.txt", "w") as f:
        f.write("\n".join(sorted(reference_set)))
    print(
        f"\nReference set (TRAIN only, for novelty + genuine yield): {len(reference_set):,} unique molecules"
    )
    print(f"Saved to {DATA_DIR / 'reference_set_train_only.txt'}")


if __name__ == "__main__":
    main()
