"""Validated exact full-TRAIN genuine-yield worker for prepared stream windows."""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path = [p for p in sys.path if ".local" not in p]
import pandas as pd
from exact_genuine_gpu import HERE, TRAIN_IDENTITY_SHA, sha256_file
from validate_exact_genuine_gpu import run_validation


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=HERE / "experiment_registry.json")
    parser.add_argument("--wait-seconds", type=int, default=10800)
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    entries = registry["entries"]
    engine, validation = run_validation()
    output = HERE / "verification/exact_genuine_gpu_service_status.json"
    completed = set()
    validation_path = HERE / "verification/exact_genuine_gpu_validation.json"
    engine_path = HERE / "verification/exact_genuine_gpu_engine_audit.json"
    engine_source_hash = sha256_file(HERE / "exact_genuine_gpu.py")
    status = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "expected_entries": len(entries),
        "GPU_validation_PASS": True,
        "full_train_fingerprint_count": engine.n_train,
        "complete": False,
    }
    deadline = time.monotonic() + args.wait_seconds
    cache_path = HERE / "cache/genuine_classifications.parquet"
    while len(completed) < len(entries):
        progress = False
        for entry in entries:
            key = entry["entry_id"]
            if key in completed:
                continue
            counts_path = Path(entry["counts_path"])
            novel_path = Path(entry["novel_unique_path"])
            if not counts_path.exists() or not novel_path.exists():
                continue
            counts = json.loads(counts_path.read_text())
            if not counts.get("complete"):
                continue
            if counts["train_identity_sha256"] != TRAIN_IDENTITY_SHA:
                raise ValueError("Window TRAIN identities differ from exact genuine-yield TRAIN")
            if counts["protocol_id"] != registry["protocol_id"]:
                raise ValueError("Prepared window uses a different protocol")
            if sha256_file(novel_path) != counts["novel_unique_sha256"]:
                raise ValueError("Novel unique Parquet checksum mismatch")
            smiles = (
                pd.read_parquet(novel_path, columns=["canonical_smiles"])
                .canonical_smiles.astype(str)
                .tolist()
            )
            if len(smiles) != counts["n_novel_unique"] or len(set(smiles)) != len(smiles):
                raise ValueError(
                    "Genuine-yield input must be the exact ordered unique novel cascade population"
                )
            start = time.perf_counter()
            flags = engine(smiles)
            genuine = sum(flags)
            row = {
                "complete": True,
                "protocol_id": registry["protocol_id"],
                "entry_id": key,
                "condition_id": entry["condition_id"],
                "model_key": entry["model_key"],
                "generation_seed": entry["generation_seed"],
                "n_novel_unique": len(smiles),
                "genuine_yield_per_10k": genuine,
                "near_duplicate_novel_count_per_10k": len(smiles) - genuine,
                "genuine_flags_ordered": flags,
                "novel_unique_path": str(novel_path),
                "threshold": 0.7,
                "full_train_fingerprint_count": engine.n_train,
                "method": "exact binary2048 FP16dot with int32threshold17I>=7sum; all TRAIN",
                "module_sha256": counts["module_sha256"],
                "raw_pool_sha256": counts["raw_pool_sha256"],
                "train_identity_sha256": TRAIN_IDENTITY_SHA,
                "novel_unique_sha256": counts["novel_unique_sha256"],
                "engine_source_sha256": engine_source_hash,
                "engine_audit_path": str(engine_path),
                "validation_path": str(validation_path),
                "validation_sha256": sha256_file(validation_path),
                "elapsed_seconds": time.perf_counter() - start,
            }
            atomic_json(entry["genuine_path"], row)
            completed.add(key)
            progress = True
            atomic_json(engine_path, engine.audit_document())
            atomic_json(
                output,
                {
                    **status,
                    "completed_entries": len(completed),
                    "cached_unique_smiles": len(engine.cache),
                    "last_entry_id": key,
                    "complete": len(completed) == len(entries),
                },
            )
            print(
                json.dumps(
                    {
                        "completed_entries": len(completed),
                        "expected_entries": len(entries),
                        "entry_id": key,
                        "n_novel_unique": len(smiles),
                        "genuine_yield_per_10k": genuine,
                        "elapsed_seconds": row["elapsed_seconds"],
                    }
                ),
                flush=True,
            )
        if progress:
            temp = cache_path.with_suffix(".tmp.parquet")
            pd.DataFrame(
                {"canonical_smiles": list(engine.cache), "genuine": list(engine.cache.values())}
            ).to_parquet(temp, index=False, compression="zstd")
            temp.replace(cache_path)
            atomic_json(
                cache_path.with_suffix(".json"),
                {
                    "train_identity_sha256": TRAIN_IDENTITY_SHA,
                    "threshold": 0.7,
                    "fingerprint_radius": 2,
                    "fingerprint_bits": 2048,
                    "unique_smiles": len(engine.cache),
                    "sha256": sha256_file(cache_path),
                },
            )
        if len(completed) == len(entries):
            break
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for all prepared novel populations")
        if not progress:
            print(
                f"Waiting for prepared windows: {len(completed)}/{len(entries)} exact genuine yields complete",
                flush=True,
            )
            time.sleep(10)
    atomic_json(
        output,
        {
            **status,
            "complete": True,
            "completed_entries": len(completed),
            "cached_unique_smiles": len(engine.cache),
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )


if __name__ == "__main__":
    main()
