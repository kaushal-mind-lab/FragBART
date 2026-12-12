"""Score prepared sweep windows against fixed TRAIN/VALIDATION references."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path = [p for p in sys.path if ".local" not in p]
import pandas as pd
from guacamol.utils.data import get_random_subset

HERE = Path(__file__).resolve().parent
SOURCE = HERE
DATA_DIR = HERE.parent / "04_main_comparison_table2/data"
sys.path.insert(0, str(SOURCE))
from inclusive_scaffold_diversity import inclusive_scaffold_diversity
from two_window_metrics import DistributionScorer, internal_diversity_with_duplicates, sha256_lines

PROTOCOL_ID = "cascade_first10000_attempts_distribution_first10000_valid_validation_v1"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def reference_context():
    train_path = DATA_DIR / "train.parquet"
    validation_path = DATA_DIR / "valid.parquet"
    train = (
        pd.read_parquet(train_path, columns=["canonical_smiles"])
        .canonical_smiles.astype(str)
        .tolist()
    )
    validation = (
        pd.read_parquet(validation_path, columns=["canonical_smiles"])
        .canonical_smiles.astype(str)
        .tolist()
    )
    kl_reference = get_random_subset(train, 10_000, seed=42)
    fcd_reference = get_random_subset(validation, 10_000, seed=42)
    refs = {
        "reference_label": "validation",
        "train_parquet_sha256": sha256_file(train_path),
        "train_rows": len(train),
        "train_identity_sha256": sha256_lines(train),
        "train_kl_subset_seed": 42,
        "train_kl_subset_sha256": sha256_lines(kl_reference),
        "validation_parquet_sha256": sha256_file(validation_path),
        "validation_rows": len(validation),
        "validation_fcd_subset_seed": 42,
        "validation_fcd_subset_sha256": sha256_lines(fcd_reference),
    }
    expected = {
        "train_parquet_sha256": "bdba4fc2f7c0621c54d9089aefb69f272c40061bd71d5675404f42be2de87560",
        "train_rows": 1_227_883,
        "train_identity_sha256": "5747fd76e1becfa6c6877061325ae19daf918cb82349b0acfe3fdba9b11a1764",
        "train_kl_subset_sha256": "e9262ad285f6ba00929b01fa62d550edfc10a5a8d629d38528381293fd15b771",
        "validation_parquet_sha256": "d6dea61663cd7955aee862d3dbc9e39bab885cd3e8f22ab2f3bbec17ceca833d",
        "validation_rows": 76_771,
        "validation_fcd_subset_sha256": "bee5b0ea25c83c30ff3dba1b18672273998ca2be1c2a27ca7d4c6d0bd7907cd2",
    }
    for key, expected_value in expected.items():
        if refs[key] != expected_value:
            raise ValueError(f"Reference mismatch for {key}")
    return refs, kl_reference, fcd_reference


def acquire(entry):
    lock = HERE / "metrics/.locks" / f"{entry['entry_id']}.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return None
    with os.fdopen(descriptor, "w") as stream:
        json.dump({"pid": os.getpid(), "entry_id": entry["entry_id"]}, stream)
    return lock


def score_entry(entry, scorer, refs):
    started = time.monotonic()
    counts = json.loads(Path(entry["counts_path"]).read_text())
    if not counts["complete"] or counts["protocol_id"] != PROTOCOL_ID:
        raise ValueError("Prepared window is incomplete or protocol-mismatched")
    windows_path = Path(entry["windows_path"])
    if sha256_file(windows_path) != counts["windows_sha256"]:
        raise ValueError("Prepared window checksum mismatch")
    frame = pd.read_parquet(windows_path)
    cascade = frame[frame.window.eq("cascade_valid")].sort_values("window_position")
    distribution = frame[frame.window.eq("distribution_valid")].sort_values("window_position")
    cascade_smiles = cascade.canonical_smiles.astype(str).tolist()
    distribution_smiles = distribution.canonical_smiles.astype(str).tolist()
    if len(cascade_smiles) != counts["n_valid"] or len(distribution_smiles) != 10_000:
        raise ValueError("Window cardinality mismatch")
    if not cascade.raw_attempt_index.lt(10_000).all():
        raise ValueError("Cascade includes attempts outside its prefix")
    if sha256_lines(cascade_smiles) != counts["cascade_valid_sha256"]:
        raise ValueError("Cascade identity checksum mismatch")
    if sha256_lines(distribution_smiles) != counts["distribution_valid_sha256"]:
        raise ValueError("Distribution identity checksum mismatch")
    if (
        counts["yield_per_10k"]
        + counts["train_recovery_count_per_10k"]
        + counts["n_duplicate_valid"]
        + counts["n_invalid_attempts"]
        != 10_000
    ):
        raise ValueError("Cascade accounting identity failed")
    row = {
        **counts,
        "entry_id": entry["entry_id"],
        "sampling": entry["sampling"],
        "reference_artifacts": refs,
        "intdiv_mol": internal_diversity_with_duplicates(cascade_smiles),
        **inclusive_scaffold_diversity(cascade_smiles),
        "window_position_index_base": 0,
        "raw_attempt_index_base": 0,
        "genuine_yield_status": "pending_separate_exact_full_train_classification",
    }
    fcd_result = scorer.fcd(distribution_smiles)
    row["raw_fcd_validation"] = fcd_result.pop("raw_fcd_test")
    row.update(fcd_result)
    row.update(scorer.kl(distribution_smiles))
    if row["n_fcd_gen_used"] != 10_000 or row["n_kl_gen_used"] != 10_000:
        raise ValueError("Distribution scorer changed the required population")
    row.update(
        {
            "complete": True,
            "completion_scope": "cascade counts/diversity plus validation FCD/train KL; genuine yield separate",
            "scoring_elapsed_seconds": round(time.monotonic() - started, 3),
            "worker_pid": os.getpid(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "worker_source_sha256": sha256_file(Path(__file__)),
        }
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=HERE / "experiment_registry.json")
    parser.add_argument("--worker-name", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    registry = json.loads(args.registry.read_text())
    refs, kl_reference, fcd_reference = reference_context()
    scorer = DistributionScorer(kl_reference, fcd_reference, device=args.device)
    atomic_json(HERE / "metrics" / f"reference_artifacts_{args.worker_name}.json", refs)
    completed_here = 0
    while True:
        completed = 0
        failures = 0
        worked = False
        for entry in registry["entries"]:
            destination = Path(entry["metrics_path"])
            if destination.exists():
                completed += 1
                continue
            failure_path = HERE / "metrics/failures" / f"{entry['entry_id']}.json"
            if failure_path.exists():
                failures += 1
                continue
            if not Path(entry["counts_path"]).exists():
                continue
            lock = acquire(entry)
            if lock is None:
                continue
            worked = True
            try:
                print(json.dumps({"event": "scoring", "entry_id": entry["entry_id"]}), flush=True)
                row = score_entry(entry, scorer, refs)
                atomic_json(destination, row)
                completed_here += 1
                print(
                    json.dumps(
                        {
                            "event": "scored",
                            "entry_id": entry["entry_id"],
                            "raw_fcd_validation": row["raw_fcd_validation"],
                            "kl_train": row["kl_train"],
                            "seconds": row["scoring_elapsed_seconds"],
                        }
                    ),
                    flush=True,
                )
            except Exception as exc:
                atomic_json(
                    failure_path,
                    {
                        "entry_id": entry["entry_id"],
                        "complete": False,
                        "error": f"{type(exc).__name__}: {exc}",
                        "traceback": traceback.format_exc(),
                        "worker": args.worker_name,
                    },
                )
            finally:
                lock.unlink(missing_ok=True)
        total_done = completed + failures
        atomic_json(
            HERE / "metrics" / f"worker_status_{args.worker_name}.json",
            {
                "completed_global_at_scan": completed,
                "failed_global": failures,
                "completed_here": completed_here,
                "expected": 225,
                "all_done": total_done == 225,
            },
        )
        if total_done == 225:
            if failures:
                raise RuntimeError(f"{failures} distribution scores failed")
            return
        if not worked:
            time.sleep(2)


if __name__ == "__main__":
    raise SystemExit(main())
