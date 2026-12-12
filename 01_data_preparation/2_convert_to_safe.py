"""Convert split SMILES to prefix-free BRICS SAFE strings."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys

sys.path = [
    p for p in sys.path if ".local" not in p
]  # Prevent user-site packages from shadowing the pinned environment.

import json
import time
import random
import hashlib
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from joblib import Parallel, delayed
from rdkit import Chem, RDLogger

import safe as sf

RDLogger.DisableLog("rdApp.*")

seed = 42
random.seed(seed)
np.random.seed(seed)

DATA_ROOT = Path(os.environ["FRAGBART_DATA_ROOT"])
FM_ROOT = DATA_ROOT / "FM"
SPLITS_DIR = FM_ROOT / "data" / "splits"
OUTPUT_DIR = FM_ROOT / "data" / "safe"

# Each joblib worker imports its own converter.
_converter = sf.SAFEConverter()


def time_elapsed(t0):
    s = int(time.time() - t0)
    return f"{s//3600:02d}h {(s%3600)//60:02d}m {s%60:02d}s"


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_one(smiles):
    """Return conversion status, SAFE string, and canonical SMILES."""
    smiles = smiles.strip()
    if not smiles:
        return ("empty", None, None)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ("rdkit_invalid", None, None)
    canonical_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    try:
        safe_str = sf.encode(canonical_smiles, slicer="brics", canonical=True, ignore_stereo=True)
        if not safe_str:
            return ("brics_failed", None, canonical_smiles)
    except Exception:
        return ("brics_failed", None, canonical_smiles)

    # Require molecular identity to survive the SAFE round trip.
    try:
        decoded_smi = _converter.decoder(safe_str, canonical=True)
        decoded_mol = Chem.MolFromSmiles(decoded_smi) if decoded_smi else None
        decoded_canonical = (
            Chem.MolToSmiles(decoded_mol, canonical=True, isomericSmiles=False)
            if decoded_mol
            else None
        )
    except Exception:
        decoded_canonical = None
    if decoded_canonical != canonical_smiles:
        return ("roundtrip_mismatch", None, canonical_smiles)

    return ("ok", safe_str, canonical_smiles)


def process_split(split_name, n_jobs, batch_size):
    t0 = time.time()
    input_path = SPLITS_DIR / f"guacamol_v1_{split_name}.smiles"
    print(
        f"\n{'='*60}\n[{split_name}] Converting SMILES -> SAFE (BRICS, no prefix)\n"
        f"  input: {input_path}\n{'='*60}",
        flush=True,
    )

    with open(input_path) as f:
        smiles_list = [line.strip() for line in f if line.strip()]
    n_total = len(smiles_list)
    print(f"  [{split_name}] {n_total:,} input SMILES", flush=True)

    results = Parallel(n_jobs=n_jobs, batch_size=batch_size, prefer="processes")(
        delayed(convert_one)(s) for s in tqdm(smiles_list, desc=f"[{split_name}] BRICS-encoding")
    )

    n_ok = sum(1 for r in results if r[0] == "ok")
    n_rdkit_invalid = sum(1 for r in results if r[0] == "rdkit_invalid")
    n_brics_failed = sum(1 for r in results if r[0] == "brics_failed")
    n_roundtrip_mismatch = sum(1 for r in results if r[0] == "roundtrip_mismatch")

    rows = [{"safe": r[1], "canonical_smiles": r[2]} for r in results if r[0] == "ok"]
    out_df = pd.DataFrame(rows, columns=["safe", "canonical_smiles"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"guacamol_v1_{split_name}__safe_brics_noprefix.parquet"
    table = pa.Table.from_pandas(out_df, preserve_index=False)
    pq.write_table(table, out_path, compression="zstd", use_dictionary=True)
    out_sha256 = sha256_of_file(out_path)

    stats = {
        "split": split_name,
        "input_path": str(input_path),
        "n_total": n_total,
        "n_success": n_ok,
        "n_rdkit_invalid": n_rdkit_invalid,
        "n_brics_failed": n_brics_failed,
        "n_roundtrip_mismatch": n_roundtrip_mismatch,
        "pct_success": round(100.0 * n_ok / n_total, 3) if n_total else 0.0,
        "output_path": str(out_path),
        "output_sha256": out_sha256,
        "elapsed": time_elapsed(t0),
    }
    stats_path = OUTPUT_DIR / f"guacamol_v1_{split_name}__safe_brics_noprefix.stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(
        f"\n[{split_name}] Done in {time_elapsed(t0)}  "
        f"success={n_ok:,} ({stats['pct_success']:.2f}%)  "
        f"rdkit_invalid={n_rdkit_invalid:,}  brics_failed={n_brics_failed:,}  "
        f"roundtrip_mismatch={n_roundtrip_mismatch:,}"
    )
    print(f"  output parquet: {out_path}")
    print(f"  SHA256: {out_sha256}")
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="FM -- SMILES -> SAFE (BRICS, no prefix) conversion"
    )
    parser.add_argument("--split", choices=["train", "valid", "test", "all"], default="all")
    parser.add_argument("--n_jobs", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=2000)
    args = parser.parse_args()

    splits = ["train", "valid", "test"] if args.split == "all" else [args.split]
    all_stats = {}
    t_start = time.time()
    for split_name in splits:
        all_stats[split_name] = process_split(split_name, args.n_jobs, args.batch_size)

    combined_path = OUTPUT_DIR / "conversion_stats_summary.json"
    with open(combined_path, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(
        f"\n{'='*60}\n[Done] all splits converted in {time_elapsed(t_start)}\n"
        f"  combined stats: {combined_path}\n{'='*60}"
    )


if __name__ == "__main__":
    main()
