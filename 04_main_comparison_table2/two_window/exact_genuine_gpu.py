"""Exact full-TRAIN Tanimoto threshold classification by binary FP16 GEMM.

Binary dot products in [0, 2048] are exact in FP16 and are converted to int32
before thresholding. Zero/zero similarity is 0; no approximation is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path = [p for p in sys.path if ".local" not in p]
import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

BITS = 2048
BYTES = BITS // 8
FULL_TRAIN_ROWS = 1_227_883
TRAIN_IDENTITY_SHA = "5747fd76e1becfa6c6877061325ae19daf918cb82349b0acfe3fdba9b11a1764"
HERE = Path(__file__).resolve().parent
POP_LOOKUP = np.asarray([i.bit_count() for i in range(256)], dtype=np.uint8)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def popcounts(packed):
    result = np.empty(len(packed), dtype=np.int32)
    for start in range(0, len(packed), 32768):
        block = packed[start : start + 32768]
        result[start : start + len(block)] = POP_LOOKUP[block].sum(axis=1, dtype=np.int32)
    return result


def pack_smiles(smiles):
    packed = np.empty((len(smiles), BYTES), dtype=np.uint8)
    counts = np.empty(len(smiles), dtype=np.int32)
    for index, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Genuine-yield input must already be a valid molecule: {smi!r}")
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=BITS)
        packed[index] = np.frombuffer(DataStructs.BitVectToBinaryText(fp), dtype=np.uint8)
        counts[index] = fp.GetNumOnBits()
    return packed, counts


class ExactGenuineGPU:
    """Classify as genuine iff maximum full-TRAIN Tanimoto is below 0.7.

    Per-instance caching uses exact canonical SMILES. Stable bit-count sorting
    and bounds skip only pairs that cannot reach the threshold.
    """

    def __init__(
        self,
        train_packed,
        train_counts=None,
        *,
        device="cuda",
        query_batch=256,
        train_tile=65536,
        provenance=None,
    ):
        if train_packed.ndim != 2 or train_packed.shape[1] != BYTES:
            raise ValueError(f"TRAIN packed array must have shape N x {BYTES}")
        if train_packed.dtype != np.uint8:
            raise ValueError("TRAIN packed fingerprints must be uint8")
        actual_counts = popcounts(train_packed)
        if train_counts is not None and not np.array_equal(actual_counts, train_counts):
            raise ValueError("TRAIN fingerprint bit counts do not match the packed data")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("This exact acceleration path requires a CUDA device")
        self.query_batch = int(query_batch)
        self.train_tile = int(train_tile)
        if min(self.query_batch, self.train_tile) < 1:
            raise ValueError("Batch/tile sizes must be positive")
        self.n_train = len(train_packed)
        self.provenance = dict(provenance or {})
        self.cache = {}
        self.calls = []
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        if hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            torch.backends.cuda.matmul.allow_fp16_accumulation = False
        order = np.argsort(actual_counts, kind="stable")
        self.train_counts_cpu = actual_counts[order]
        self.train_counts = torch.as_tensor(self.train_counts_cpu.copy(), device=self.device)
        self.train_binary = torch.empty(
            (self.n_train, BITS), device=self.device, dtype=torch.float16
        )
        for start in range(0, self.n_train, self.train_tile):
            end = min(start + self.train_tile, self.n_train)
            block = np.asarray(train_packed[order[start:end]]).copy()
            self.train_binary[start:end] = self._unpack(block)
        torch.cuda.synchronize(self.device)

    def _unpack(self, packed):
        tensor = torch.as_tensor(np.asarray(packed).copy(), dtype=torch.uint8, device=self.device)
        shifts = torch.arange(8, dtype=torch.uint8, device=self.device)
        return ((tensor[:, :, None] >> shifts) & 1).reshape(len(packed), BITS).to(torch.float16)

    @classmethod
    def from_cache(cls, cache_directory=HERE / "cache", **kwargs):
        directory = Path(cache_directory)
        packed_path = directory / "train_morgan_r2_b2048_packed.npy"
        counts_path = directory / "train_morgan_r2_b2048_counts.npy"
        manifest_path = directory / "train_morgan_r2_b2048_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        packed = np.load(packed_path, mmap_mode="r")
        counts = np.load(counts_path, mmap_mode="r")
        if len(packed) != FULL_TRAIN_ROWS or len(counts) != FULL_TRAIN_ROWS:
            raise ValueError("Genuine yield requires all 1,227,883 TRAIN fingerprints")
        packed_hash = sha256_file(packed_path)
        counts_hash = sha256_file(counts_path)
        if not manifest.get("complete") or manifest.get("train_subsampled") is not False:
            raise ValueError("Full-TRAIN fingerprint cache must be complete and not subsampled")
        if manifest.get("radius") != 2 or manifest.get("n_bits") != BITS:
            raise ValueError("The genuine-yield fingerprint must be Morgan radius2/2048bits")
        if (
            packed_hash != manifest.get("packed_sha256")
            or counts_hash != manifest.get("counts_sha256")
            or manifest.get("train_identity_sha256") != TRAIN_IDENTITY_SHA
        ):
            raise ValueError("Packed TRAIN cache does not match its full-TRAIN provenance manifest")
        return cls(
            packed,
            counts,
            provenance={
                "manifest": str(manifest_path.resolve()),
                "manifest_sha256": sha256_file(manifest_path),
                "packed_sha256": packed_hash,
                "counts_sha256": counts_hash,
                "train_identity_sha256": TRAIN_IDENTITY_SHA,
            },
            **kwargs,
        )

    @torch.inference_mode()
    def has_neighbor_packed(self, query_packed, query_counts=None):
        """True iff at least one TRAIN fingerprint has TC >= 0.7."""
        if query_packed.shape != (len(query_packed), BYTES) or query_packed.dtype != np.uint8:
            raise ValueError("Query packed fingerprints must have shape N x 256 and dtype uint8")
        actual_counts = popcounts(query_packed)
        if query_counts is not None and not np.array_equal(actual_counts, query_counts):
            raise ValueError("Query fingerprint bit counts do not match the packed data")
        order = np.argsort(actual_counts, kind="stable")
        result = np.zeros(len(query_packed), dtype=bool)
        for begin in range(0, len(order), self.query_batch):
            indices = order[begin : begin + self.query_batch]
            counts = actual_counts[indices]
            queries = self._unpack(query_packed[indices])
            qcounts = torch.as_tensor(counts.copy(), device=self.device, dtype=torch.int32)
            # For TC>=.7, TRAIN popcount must be in [ceil(.7*q), floor(q/.7)].
            lower = (7 * int(counts.min()) + 9) // 10
            upper = (10 * int(counts.max())) // 7
            start = int(np.searchsorted(self.train_counts_cpu, lower, side="left"))
            stop = int(np.searchsorted(self.train_counts_cpu, upper, side="right"))
            found = torch.zeros(len(indices), device=self.device, dtype=torch.bool)
            for left in range(start, stop, self.train_tile):
                right = min(left + self.train_tile, stop)
                # Binary FP16 dot products are exact integers <=2048.
                intersections = torch.mm(queries, self.train_binary[left:right].T).to(torch.int32)
                sums = qcounts[:, None] + self.train_counts[left:right][None, :]
                # I/(sum-I)>=7/10 iff17*I>=7*sum. RDKit defines 0/0 as0.
                neighbors = (17 * intersections >= 7 * sums) & (sums > 0)
                found |= neighbors.any(dim=1)
                if bool(found.all()):
                    break
            result[indices] = found.cpu().numpy()
        return result

    def classify_smiles(self, novel_canonical_smiles):
        start = time.perf_counter()
        values = list(novel_canonical_smiles)
        missing = list(dict.fromkeys(s for s in values if s not in self.cache))
        if missing:
            packed, counts = pack_smiles(missing)
            neighbors = self.has_neighbor_packed(packed, counts)
            self.cache.update((s, not bool(hit)) for s, hit in zip(missing, neighbors))
        result = [self.cache[s] for s in values]
        self.calls.append(
            {
                "n_queries": len(values),
                "n_new_classifications": len(missing),
                "n_genuine": sum(result),
                "n_train": self.n_train,
                "elapsed_seconds": time.perf_counter() - start,
            }
        )
        return result

    __call__ = classify_smiles

    def audit_document(self):
        return {
            "method": "exact binary2048 FP16 GEMM -> int32 threshold17I>=7sum",
            "threshold": 0.7,
            "genuine_rule": "max full-TRAIN TC <0.7",
            "full_train_fingerprint_count": self.n_train,
            "fingerprint_radius": 2,
            "fingerprint_bits": BITS,
            "device": str(self.device),
            "query_batch": self.query_batch,
            "train_tile": self.train_tile,
            "tf32": False,
            "cached_distinct_molecules": len(self.cache),
            "provenance": self.provenance,
            "calls": self.calls,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smiles-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=HERE / "cache")
    parser.add_argument("--query-batch", type=int, default=256)
    parser.add_argument("--train-tile", type=int, default=65536)
    args = parser.parse_args()
    RDLogger.DisableLog("rdApp.*")
    values = args.smiles_file.read_text().splitlines()
    engine = ExactGenuineGPU.from_cache(
        args.cache_dir, query_batch=args.query_batch, train_tile=args.train_tile
    )
    flags = engine(values)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"smiles": values, "genuine": flags, "audit": engine.audit_document()}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
