"""Build the exact ordered full-TRAIN Morgan radius-2/2048 index.

Fingerprints use RDKit binary serialization; unpacking requires little-endian
bit order. No TRAIN rows are subsampled.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

sys.path = [p for p in sys.path if ".local" not in p]
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXPECTED_TRAIN_ROWS = 1_227_883
EXPECTED_TRAIN_IDENTITY_SHA256 = "5747fd76e1becfa6c6877061325ae19daf918cb82349b0acfe3fdba9b11a1764"
EXPECTED_TRAIN_PARQUET_SHA256 = "bdba4fc2f7c0621c54d9089aefb69f272c40061bd71d5675404f42be2de87560"


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity_sha(values):
    h = hashlib.sha256()
    for value in values:
        h.update(value.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_chunk(start, smiles):
    RDLogger.DisableLog("rdApp.*")
    packed = np.empty((len(smiles), 256), dtype=np.uint8)
    counts = np.empty(len(smiles), dtype=np.int32)
    for index, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"TRAIN identity at row {start+index} cannot be fingerprinted")
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
        serialized = DataStructs.BitVectToBinaryText(fp)
        if len(serialized) != 256:
            raise ValueError("Unexpected Morgan fingerprint serialization size")
        packed[index] = np.frombuffer(serialized, dtype=np.uint8)
        counts[index] = fp.GetNumOnBits()
    return start, packed, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT / "data/train.parquet")
    parser.add_argument("--cache-dir", type=Path, default=HERE / "cache")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=8192)
    args = parser.parse_args()
    if args.workers < 1 or args.chunk_size < 1:
        parser.error("workers and chunk size must be positive")
    start_time = time.time()
    actual_parquet_sha = file_sha(args.train)
    if actual_parquet_sha != EXPECTED_TRAIN_PARQUET_SHA256:
        raise ValueError("TRAIN parquet SHA does not match the established full reference")
    train = (
        pd.read_parquet(args.train, columns=["canonical_smiles"])
        .canonical_smiles.astype(str)
        .tolist()
    )
    actual_identity_sha = identity_sha(train)
    if len(train) != EXPECTED_TRAIN_ROWS or actual_identity_sha != EXPECTED_TRAIN_IDENTITY_SHA256:
        raise ValueError("TRAIN ordered identities/count do not match the full reference")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    stem = "train_morgan_r2_b2048"
    packed_path = args.cache_dir / (stem + "_packed.npy")
    counts_path = args.cache_dir / (stem + "_counts.npy")
    manifest_path = args.cache_dir / (stem + "_manifest.json")
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        if not saved.get("complete"):
            raise ValueError("Existing cache manifest is incomplete")
        for key, path in (("packed_sha256", packed_path), ("counts_sha256", counts_path)):
            if file_sha(path) != saved[key]:
                raise ValueError("Existing fingerprint cache hash mismatch")
        if saved["train_identity_sha256"] != actual_identity_sha:
            raise ValueError("Existing fingerprint cache uses different TRAIN identities")
        print(json.dumps({"event": "cache_reused", "manifest": str(manifest_path)}), flush=True)
        return
    temp_packed = packed_path.with_suffix(".tmp.npy")
    temp_counts = counts_path.with_suffix(".tmp.npy")
    packed = np.lib.format.open_memmap(
        temp_packed, mode="w+", dtype=np.uint8, shape=(len(train), 256)
    )
    counts = np.lib.format.open_memmap(temp_counts, mode="w+", dtype=np.int32, shape=(len(train),))
    completed = 0
    context = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as executor:
        futures = [
            executor.submit(build_chunk, i, train[i : i + args.chunk_size])
            for i in range(0, len(train), args.chunk_size)
        ]
        for future in as_completed(futures):
            offset, bits, onbits = future.result()
            packed[offset : offset + len(bits)] = bits
            counts[offset : offset + len(bits)] = onbits
            completed += len(bits)
            if completed % (args.chunk_size * 8) < args.chunk_size or completed == len(train):
                print(
                    json.dumps(
                        {
                            "event": "fingerprints",
                            "completed_rows": completed,
                            "expected_rows": len(train),
                            "elapsed_seconds": round(time.time() - start_time, 3),
                        }
                    ),
                    flush=True,
                )
    packed.flush()
    counts.flush()
    del packed, counts
    temp_packed.replace(packed_path)
    temp_counts.replace(counts_path)
    # Verify every packed bit count independently.
    read_packed = np.load(packed_path, mmap_mode="r")
    read_counts = np.load(counts_path, mmap_mode="r")
    lookup = np.asarray([int(value).bit_count() for value in range(256)], dtype=np.uint8)
    for i in range(0, len(train), 65536):
        actual = lookup[read_packed[i : i + 65536]].sum(axis=1, dtype=np.int32)
        np.testing.assert_array_equal(actual, read_counts[i : i + 65536])
    manifest = {
        "complete": True,
        "train_parquet": str(args.train.resolve()),
        "train_parquet_sha256": actual_parquet_sha,
        "train_identity_sha256": actual_identity_sha,
        "train_rows": len(train),
        "train_subsampled": False,
        "radius": 2,
        "n_bits": 2048,
        "rdkit_serialization": "DataStructs.BitVectToBinaryText",
        "unpack_bitorder": "little",
        "packed_path": str(packed_path.resolve()),
        "counts_path": str(counts_path.resolve()),
        "packed_shape": [len(train), 256],
        "packed_dtype": "uint8",
        "counts_dtype": "int32",
        "packed_sha256": file_sha(packed_path),
        "counts_sha256": file_sha(counts_path),
        "all_bitcounts_independently_checked": True,
        "workers": args.workers,
        "elapsed_seconds": round(time.time() - start_time, 3),
        "source_sha256": file_sha(Path(__file__)),
    }
    tmp = manifest_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(manifest_path)
    print(json.dumps({"event": "cache_complete", **manifest}), flush=True)


if __name__ == "__main__":
    main()
