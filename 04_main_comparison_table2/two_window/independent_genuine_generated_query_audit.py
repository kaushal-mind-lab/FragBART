"""Independent CPU-RDKit full-TRAIN checks of actual generated GPU labels."""

import argparse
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
FULL_FPS = None
TRAIN_SHA = "5747fd76e1becfa6c6877061325ae19daf918cb82349b0acfe3fdba9b11a1764"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def oracle(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Audit received invalid purportedly valid novel molecule")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    maximum = max(DataStructs.BulkTanimotoSimilarity(fp, FULL_FPS))
    return smiles, float(maximum), bool(maximum < 0.7)


def atomic_json(path, value):
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def sample_indices(flags):
    if not flags:
        return []
    true = [i for i, v in enumerate(flags) if v]
    false = [i for i, v in enumerate(flags) if not v]
    choices = []
    for group in (true, false):
        if group:
            choices.extend([group[0], group[-1]])
    choices.extend([len(flags) // 2, len(flags) // 4, 3 * len(flags) // 4, 0, len(flags) - 1])
    return list(dict.fromkeys(choices))[:5]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        raise ValueError("CPU audit allows at most eight workers")
    RDLogger.DisableLog("rdApp.*")
    start = time.perf_counter()
    registry = json.loads((HERE / "experiment_registry.json").read_text())
    cache_dir = HERE / "cache"
    manifest = json.loads((cache_dir / "train_morgan_r2_b2048_manifest.json").read_text())
    packed = np.load(cache_dir / "train_morgan_r2_b2048_packed.npy", mmap_mode="r")
    assert len(packed) == 1227883 and manifest["train_identity_sha256"] == TRAIN_SHA
    assert sha(cache_dir / "train_morgan_r2_b2048_packed.npy") == manifest["packed_sha256"]
    global FULL_FPS
    FULL_FPS = [DataStructs.CreateFromBinaryText(row.tobytes()) for row in packed]
    print(f"Independent CPU oracle loaded all {len(FULL_FPS)} TRAIN fingerprints", flush=True)
    completed = set()
    rows = []
    memo = {}
    output = HERE / "verification/independent_genuine_generated_query_audit.json"
    output.parent.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(args.workers) as pool:
        while len(completed) < len(registry["entries"]):
            pending = []
            for entry in registry["entries"]:
                if entry["entry_id"] in completed:
                    continue
                p = Path(entry["genuine_path"])
                if not p.exists():
                    continue
                genuine = json.loads(p.read_text())
                if not genuine.get("complete"):
                    continue
                assert genuine["train_identity_sha256"] == TRAIN_SHA
                novel_path = Path(entry["novel_unique_path"])
                assert sha(novel_path) == genuine["novel_unique_sha256"]
                values = (
                    pd.read_parquet(novel_path, columns=["canonical_smiles"])
                    .canonical_smiles.astype(str)
                    .tolist()
                )
                flags = genuine["genuine_flags_ordered"]
                assert len(values) == len(flags) == genuine["n_novel_unique"]
                selected = sample_indices(flags)
                pending.append((entry, genuine, values, flags, selected))
            missing = list(
                dict.fromkeys(
                    values[index]
                    for _, _, values, _, indices in pending
                    for index in indices
                    if values[index] not in memo
                )
            )
            for smi, maximum, flag in pool.imap_unordered(oracle, missing, chunksize=1):
                memo[smi] = (maximum, flag)
            for entry, genuine, values, flags, indices in pending:
                for index in indices:
                    maximum, actual = memo[values[index]]
                    assert actual is bool(flags[index]), (
                        entry["entry_id"],
                        index,
                        maximum,
                        actual,
                        flags[index],
                    )
                    rows.append(
                        {
                            "entry_id": entry["entry_id"],
                            "novel_position": index,
                            "canonical_smiles": values[index],
                            "GPU_genuine": bool(flags[index]),
                            "RDKit_genuine": actual,
                            "maximum_full_TRAIN_tanimoto": maximum,
                            "full_TRAIN_fingerprints_compared": len(FULL_FPS),
                        }
                    )
                completed.add(entry["entry_id"])
            document = {
                "complete": len(completed) == len(registry["entries"]),
                "all_compared_labels_match": True,
                "expected_entries": len(registry["entries"]),
                "entries_checked": len(completed),
                "query_checks": len(rows),
                "distinct_generated_smiles_checked": len(memo),
                "full_TRAIN_fingerprint_count": len(FULL_FPS),
                "train_identity_sha256": TRAIN_SHA,
                "reference_method": "independent RDKit MorganR2/2048 and full BulkTanimotoSimilarity maximum; no GPU, no pruning",
                "sampling": "up to5 actual novel cascade molecules per entry; both classes sampled when available",
                "exact_threshold_0p7_cases": sum(
                    row["maximum_full_TRAIN_tanimoto"] == 0.7 for row in rows
                ),
                "workers": args.workers,
                "elapsed_seconds": time.perf_counter() - start,
                "source_sha256": sha(Path(__file__)),
                "rows": rows,
            }
            atomic_json(output, document)
            if pending:
                print(json.dumps({k: v for k, v in document.items() if k != "rows"}), flush=True)
            if len(completed) == len(registry["entries"]):
                break
            time.sleep(10)


if __name__ == "__main__":
    main()
