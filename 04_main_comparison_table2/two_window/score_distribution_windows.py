"""Concurrently claim prepared windows and score diversity, FCD, and KL.

Exact genuine yield remains a separate full-TRAIN service. Distribution
shortfalls are never substituted or reduced.
"""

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
from two_window_metrics import (
    DistributionScorer,
    internal_diversity_with_duplicates,
    sha256_lines,
    PROTOCOL_ID,
)
from inclusive_scaffold_diversity import inclusive_scaffold_diversity
import contextlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def acquire(entry):
    lock = HERE / "metrics/.locks" / (entry["entry_id"] + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            saved = json.loads(lock.read_text())
            os.kill(int(saved["pid"]), 0)
        except ProcessLookupError:
            with contextlib.suppress(FileNotFoundError):
                lock.replace(lock.with_suffix(f".stale_{int(time.time())}"))
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        return None
    with os.fdopen(descriptor, "w") as stream:
        json.dump(
            {"pid": os.getpid(), "started_unix": time.time(), "entry_id": entry["entry_id"]}, stream
        )
    return lock


def reference_context():
    train_path = ROOT / "data/train.parquet"
    test_path = ROOT / "data/test.parquet"
    train = (
        pd.read_parquet(train_path, columns=["canonical_smiles"])
        .canonical_smiles.astype(str)
        .tolist()
    )
    test = (
        pd.read_parquet(test_path, columns=["canonical_smiles"])
        .canonical_smiles.astype(str)
        .tolist()
    )
    kl = get_random_subset(train, 10000, seed=42)
    fcd = get_random_subset(test, 10000, seed=42)
    refs = {
        "train_parquet_sha256": file_sha(train_path),
        "train_rows": len(train),
        "train_identity_sha256": sha256_lines(train),
        "train_kl_subset_seed": 42,
        "train_kl_subset_sha256": sha256_lines(kl),
        "test_parquet_sha256": file_sha(test_path),
        "test_rows": len(test),
        "test_fcd_subset_seed": 42,
        "test_fcd_subset_sha256": sha256_lines(fcd),
    }
    expected = {
        "train_parquet_sha256": "bdba4fc2f7c0621c54d9089aefb69f272c40061bd71d5675404f42be2de87560",
        "train_rows": 1227883,
        "train_identity_sha256": "5747fd76e1becfa6c6877061325ae19daf918cb82349b0acfe3fdba9b11a1764",
        "train_kl_subset_sha256": "e9262ad285f6ba00929b01fa62d550edfc10a5a8d629d38528381293fd15b771",
        "test_parquet_sha256": "cacf67b0d43c11e12cd5a1f24c84c87a4492db310d73722176af99604083f964",
        "test_rows": 230151,
        "test_fcd_subset_sha256": "17a4c1da50cc3163e98994d5cdfea6285b78e95adcf9c21d7f3539e5fe461874",
    }
    for name, value in expected.items():
        if refs[name] != value:
            raise ValueError(f"Reference mismatch: {name}")
    return refs, kl, fcd


def score_entry(entry, scorer, refs):
    begin = time.monotonic()
    counts = json.loads(Path(entry["counts_path"]).read_text())
    if not counts["complete"] or counts["protocol_id"] != PROTOCOL_ID:
        raise ValueError("Prepared window is incomplete or uses a different protocol")
    path = Path(entry["windows_path"])
    if file_sha(path) != counts["windows_sha256"]:
        raise ValueError("Prepared window artifact SHA mismatch")
    if file_sha(HERE / "two_window_metrics.py") != counts["module_sha256"]:
        raise ValueError("Window preparation source changed; frozen scorer hash binding failed")
    frame = pd.read_parquet(path)
    cascade = frame.loc[frame.window.eq("cascade_valid")].sort_values("window_position")
    distribution = frame.loc[frame.window.eq("distribution_valid")].sort_values("window_position")
    cascade_smiles = cascade.canonical_smiles.astype(str).tolist()
    distribution_smiles = distribution.canonical_smiles.astype(str).tolist()
    assert len(cascade_smiles) == counts["n_valid"]
    assert len(distribution_smiles) == 10000
    assert cascade.raw_attempt_index.lt(10000).all()
    assert sha256_lines(cascade_smiles) == counts["cascade_valid_sha256"]
    assert sha256_lines(distribution_smiles) == counts["distribution_valid_sha256"]
    assert (
        counts["yield_per_10k"]
        + counts["train_recovery_count_per_10k"]
        + counts["n_duplicate_valid"]
        + counts["n_invalid_attempts"]
        == 10000
    )
    scaffold_result = inclusive_scaffold_diversity(cascade_smiles)
    row = {
        **counts,
        "entry_id": entry["entry_id"],
        "condition_id": entry["condition_id"],
        "model_key": entry["model_key"],
        "generation_seed": entry["generation_seed"],
        "sampling": entry["sampling"],
        "reference_artifacts": refs,
        "intdiv_mol": internal_diversity_with_duplicates(cascade_smiles),
        **scaffold_result,
        "window_position_index_base": 0,
        "raw_attempt_index_base": 0,
        "genuine_yield_status": "pending_separate_exact_full_train_classification",
    }
    assert row["n_scaffold_observations"] == row["n_valid"]
    row.update(scorer.fcd(distribution_smiles))
    row.update(scorer.kl(distribution_smiles))
    assert row["n_fcd_gen_used"] == row["n_kl_gen_used"] == 10000
    row.update(
        {
            "complete": True,
            "completion_scope": "cascade counts/diversity plus distribution FCD/KL; genuine yield separate",
            "scoring_elapsed_seconds": round(time.monotonic() - begin, 3),
            "worker_pid": os.getpid(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "worker_source_sha256": file_sha(Path(__file__)),
        }
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=HERE / "experiment_registry.json")
    parser.add_argument("--wait-seconds", type=int, default=7200)
    parser.add_argument("--worker-name", default=f"pid_{os.getpid()}")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    registry = json.loads(args.registry.read_text())
    refs, kl, fcd = reference_context()
    scorer = DistributionScorer(kl, fcd, device=args.device)
    atomic_json(HERE / "metrics" / ("reference_artifacts_" + args.worker_name + ".json"), refs)
    failures = HERE / "metrics/failures"
    deadline = time.monotonic() + args.wait_seconds
    completed_here = 0
    while True:
        completed = 0
        failed = 0
        worked = False
        for entry in registry["entries"]:
            destination = Path(entry["metrics_path"])
            if destination.exists():
                completed += 1
                continue
            failure_path = failures / (entry["entry_id"] + ".json")
            if failure_path.exists():
                failed += 1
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
                            "raw_fcd_test": row["raw_fcd_test"],
                            "kl_train": row["kl_train"],
                            "seconds": row["scoring_elapsed_seconds"],
                        }
                    ),
                    flush=True,
                )
            except Exception as exc:
                failure = {
                    "entry_id": entry["entry_id"],
                    "complete": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "worker": args.worker_name,
                }
                atomic_json(failure_path, failure)
                print(json.dumps({"event": "score_failure", **failure}), flush=True)
            finally:
                lock.unlink(missing_ok=True)
        status = {
            "completed_global": completed,
            "failed_global": failed,
            "completed_here": completed_here,
            "expected": registry["expected_entries"],
            "all_done": completed + failed == registry["expected_entries"],
        }
        atomic_json(HERE / "metrics" / ("worker_status_" + args.worker_name + ".json"), status)
        if status["all_done"]:
            if failed:
                raise RuntimeError(f"{failed} distribution scores failed")
            break
        if time.monotonic() >= deadline:
            raise TimeoutError("Waiting for prepared windows exceeded deadline")
        if not worked:
            time.sleep(2)


if __name__ == "__main__":
    main()
