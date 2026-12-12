"""Validate exact integer/GPU Tanimoto classification against RDKit."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import time

sys.path = [p for p in sys.path if ".local" not in p]
import numpy as np
import torch
from rdkit import DataStructs, RDLogger
from exact_genuine_gpu import ExactGenuineGPU, POP_LOOKUP, BITS, HERE, pack_smiles


def synthetic_arrays():
    rng = np.random.default_rng(424242)
    probabilities = rng.choice([0, 0.005, 0.03, 0.1, 0.5, 0.7, 0.95, 1], size=512)
    bits = rng.random((512, BITS)) < probabilities[:, None]
    # Include the exact 7/10 boundary and adjacent cases.
    edge = []
    for n in [0, 6, 7, 8, 10, 1023, 1024, 1025, 1400, 2047, 2048]:
        row = np.zeros(BITS, dtype=np.uint8)
        row[:n] = 1
        edge.append(row)
    train = np.vstack([np.asarray(edge), bits[:300]])
    query = np.vstack([np.asarray(edge), bits[300:]])
    return np.packbits(train, axis=1, bitorder="little"), np.packbits(
        query, axis=1, bitorder="little"
    )


def validate_cpu_integer(train, query):
    fps = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in train]
    train_counts = POP_LOOKUP[train].sum(axis=1, dtype=np.int32)
    all_expected = []
    pairs = 0
    for row in query:
        fp = DataStructs.CreateFromBinaryText(row.tobytes())
        similarities = np.asarray(DataStructs.BulkTanimotoSimilarity(fp, fps))
        intersections = POP_LOOKUP[np.bitwise_and(train, row)].sum(axis=1, dtype=np.int32)
        sums = train_counts + fp.GetNumOnBits()
        integer = (17 * intersections >= 7 * sums) & (sums > 0)
        assert np.array_equal(integer, similarities >= 0.7)
        all_expected.append(bool((similarities >= 0.7).any()))
        pairs += len(train)
    # FP16 exactly represents these integer dot products through 2048.
    for n in [0, 1, 6, 7, 8, 10, 1023, 1024, 1025, 1400, 2047, 2048]:
        a = np.zeros(BITS, dtype=np.float16)
        a[:n] = 1
        assert int(np.dot(a, np.ones(BITS, dtype=np.float16))) == n
    return np.asarray(all_expected), pairs


def run_validation(
    cache_dir=HERE / "cache", output=HERE / "verification/exact_genuine_gpu_validation.json"
):
    import pandas as pd

    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(2)
    start = time.perf_counter()
    train, query = synthetic_arrays()
    expected, pairs = validate_cpu_integer(train, query)
    toy = ExactGenuineGPU(train, device="cuda", query_batch=31, train_tile=37)
    got = toy.has_neighbor_packed(query)
    assert np.array_equal(got, expected)
    # Compare every synthetic dot product, including 2048-bit vectors.
    qbits = toy._unpack(query)
    dots = torch.mm(qbits, toy.train_binary.T).cpu().numpy().astype(np.int32)
    train_bits = np.unpackbits(train, axis=1, bitorder="little").astype(np.int32)
    q_bits = np.unpackbits(query, axis=1, bitorder="little").astype(np.int32)
    sort = np.argsort(POP_LOOKUP[train].sum(axis=1), kind="stable")
    exact = q_bits @ train_bits[sort].T
    assert np.array_equal(dots, exact)
    del toy, qbits, dots, train_bits, q_bits, exact
    torch.cuda.empty_cache()
    loaded = time.perf_counter()
    engine = ExactGenuineGPU.from_cache(cache_dir, device="cuda")
    load_seconds = time.perf_counter() - loaded
    packed = np.load(Path(cache_dir) / "train_morgan_r2_b2048_packed.npy", mmap_mode="r")
    # Check 24 molecules exhaustively against full TRAIN.
    full_fps = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in packed]
    train_smiles = (
        pd.read_parquet(HERE.parent / "data/train.parquet", columns=["canonical_smiles"])
        .canonical_smiles.astype(str)
        .tolist()
    )
    test_smiles = (
        pd.read_parquet(HERE.parent / "data/test.parquet", columns=["canonical_smiles"])
        .canonical_smiles.astype(str)
        .tolist()
    )
    real = train_smiles[:8] + test_smiles[:16]
    real_packed, _ = pack_smiles(real)
    cpu = []
    cpu_max = []
    for row in real_packed:
        fp = DataStructs.CreateFromBinaryText(row.tobytes())
        value = max(DataStructs.BulkTanimotoSimilarity(fp, full_fps))
        cpu_max.append(float(value))
        cpu.append(value < 0.7)
    gpu = engine(real)
    assert gpu == cpu
    del full_fps
    benchmark_start = time.perf_counter()
    benchmark_flags = engine(test_smiles[:10000])
    torch.cuda.synchronize()
    benchmark_seconds = time.perf_counter() - benchmark_start
    document = {
        "complete": True,
        "pass": True,
        "method": "exact FP16binary2048dot -> int32threshold",
        "synthetic_pairwise_threshold_checks": pairs,
        "synthetic_query_count": len(query),
        "synthetic_train_count": len(train),
        "all_synthetic_dot_products_integer_exact": True,
        "edge_cases": "zero vectors, exact7/10, immediatelybelow/above, dense1023/1024/1025/2047/2048bits",
        "full_train_reference_queries": len(real),
        "full_train_fingerprint_count": len(packed),
        "full_train_exhaustive_rdkit_match": True,
        "full_train_rdkit_max_similarities": cpu_max,
        "full_train_load_seconds": load_seconds,
        "benchmark_queries": 10000,
        "benchmark_queries_genuine": sum(benchmark_flags),
        "benchmark_seconds": benchmark_seconds,
        "gpu_name": torch.cuda.get_device_name(),
        "elapsed_seconds": time.perf_counter() - start,
        "engine_provenance": engine.provenance,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2) + "\n")
    print(json.dumps(document), flush=True)
    return engine, document


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if args.cpu_only:
        expected, pairs = validate_cpu_integer(*synthetic_arrays())
        print(
            json.dumps(
                {"CPU_integer_RDKit_PASS": True, "pairwise_checks": pairs, "queries": len(expected)}
            )
        )
    else:
        run_validation()
