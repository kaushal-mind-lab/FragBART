"""Compute exact genuine yield for every prepared validation-sweep stream."""

import argparse
import json
from pathlib import Path
import sys
import time

import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE
sys.path.insert(0, str(SOURCE))
from exact_genuine_gpu import TRAIN_IDENTITY_SHA, sha256_file
from validate_exact_genuine_gpu import run_validation

PROTOCOL_ID = "cascade_first10000_attempts_distribution_first10000_valid_validation_v1"


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=HERE / "experiment_registry.json")
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    engine, validation = run_validation()
    output = HERE / "verification/exact_genuine_gpu_service_status.json"
    cache_path = HERE / "cache/genuine_classifications.parquet"
    completed = 0
    for entry in registry["entries"]:
        destination = Path(entry["genuine_path"])
        if destination.exists():
            completed += 1
            continue
        counts_path = Path(entry["counts_path"])
        novel_path = Path(entry["novel_unique_path"])
        if not counts_path.exists() or not novel_path.exists():
            raise FileNotFoundError(
                f"Prepared genuine-yield input is missing for {entry['entry_id']}"
            )
        counts = json.loads(counts_path.read_text())
        if counts["train_identity_sha256"] != TRAIN_IDENTITY_SHA:
            raise ValueError("Window TRAIN identities differ from exact genuine-yield TRAIN")
        if counts["protocol_id"] != PROTOCOL_ID:
            raise ValueError("Prepared window protocol mismatch")
        if sha256_file(novel_path) != counts["novel_unique_sha256"]:
            raise ValueError("Novel-unique artifact checksum mismatch")
        smiles = (
            pd.read_parquet(novel_path, columns=["canonical_smiles"])
            .canonical_smiles.astype(str)
            .tolist()
        )
        if len(smiles) != counts["n_novel_unique"] or len(set(smiles)) != len(smiles):
            raise ValueError("Genuine-yield input is not the exact unique novel cascade population")
        started = time.perf_counter()
        flags = engine(smiles)
        genuine = sum(flags)
        row = {
            "complete": True,
            "protocol_id": PROTOCOL_ID,
            "entry_id": entry["entry_id"],
            "condition_label": entry["condition_label"],
            "training_seed": entry["training_seed"],
            "generation_seed": entry["generation_seed"],
            "n_novel_unique": len(smiles),
            "genuine_yield_per_10k": genuine,
            "near_duplicate_novel_count_per_10k": len(smiles) - genuine,
            "genuine_flags_ordered": flags,
            "novel_unique_path": str(novel_path),
            "threshold": 0.7,
            "threshold_relation": "strictly below",
            "full_train_fingerprint_count": engine.n_train,
            "fingerprint_radius": 2,
            "fingerprint_bits": 2048,
            "method": "exact binary2048 FP16dot with integer threshold; all TRAIN",
            "train_identity_sha256": TRAIN_IDENTITY_SHA,
            "novel_unique_sha256": counts["novel_unique_sha256"],
            "validation_pass": bool(validation),
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_json(destination, row)
        completed += 1
        atomic_json(
            output,
            {
                "complete": completed == 225,
                "completed_entries": completed,
                "expected_entries": 225,
                "full_train_fingerprint_count": engine.n_train,
                "GPU_validation_PASS": True,
                "cached_unique_smiles": len(engine.cache),
                "last_entry_id": entry["entry_id"],
            },
        )
        print(
            json.dumps(
                {
                    "completed_entries": completed,
                    "entry_id": entry["entry_id"],
                    "n_novel_unique": len(smiles),
                    "genuine_yield_per_10k": genuine,
                    "seconds": row["elapsed_seconds"],
                }
            ),
            flush=True,
        )
    temporary = cache_path.with_suffix(".tmp.parquet")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "canonical_smiles": list(engine.cache),
            "genuine": list(engine.cache.values()),
        }
    ).to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(cache_path)
    atomic_json(
        output,
        {
            "complete": True,
            "completed_entries": completed,
            "expected_entries": 225,
            "full_train_fingerprint_count": engine.n_train,
            "GPU_validation_PASS": True,
            "cached_unique_smiles": len(engine.cache),
            "cache_sha256": sha256_file(cache_path),
        },
    )


if __name__ == "__main__":
    raise SystemExit(main())
