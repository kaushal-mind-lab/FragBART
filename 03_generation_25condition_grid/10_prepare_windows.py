"""Build the 225-entry registry and prepare exact cascade/distribution windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE
DATA_DIR = HERE.parent / "04_main_comparison_table2/data"
sys.path.insert(0, str(SOURCE))
from two_window_metrics import PROTOCOL_ID as WINDOW_PROTOCOL_ID
from two_window_metrics import prepare_windows, save_window_artifact, sha256_lines

PROTOCOL_ID = "cascade_first10000_attempts_distribution_first10000_valid_validation_v1"
TRAIN_SHA = "5747fd76e1becfa6c6877061325ae19daf918cb82349b0acfe3fdba9b11a1764"
TRAIN_SET = None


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
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def build_registry():
    entries = []
    for queue_path in sorted(HERE.glob("queue_gpu*.json")):
        for job in json.loads(queue_path.read_text()):
            label = job["condition_label"]
            training_seed = int(job["training_seed"])
            for generation_seed in job["generation_seeds"]:
                entry_id = f"{label}__train_{training_seed}__gen_{generation_seed}"
                pool = (
                    HERE
                    / "pools"
                    / label
                    / f"training_seed_{training_seed}"
                    / f"generation_seed_{generation_seed}_raw_stream.parquet"
                )
                prepared = HERE / "prepared_windows" / entry_id
                entries.append(
                    {
                        "entry_id": entry_id,
                        "condition_label": label,
                        "p_full": job["p_full"],
                        "mask_fraction": job["mask_fraction"],
                        "training_seed": training_seed,
                        "generation_seed": generation_seed,
                        "raw_pool_path": str(pool),
                        "raw_column": "raw_safe",
                        "representation": "safe",
                        "sampling": {
                            "temperature": 1.0,
                            "top_p": 1.0,
                            "top_k": 50,
                            "max_total_length": 202,
                            "generation_batch_size": 256,
                        },
                        "prepared_dir": str(prepared),
                        "windows_path": str(prepared / "windows.parquet"),
                        "counts_path": str(prepared / "counts.json"),
                        "novel_unique_path": str(prepared / "novel_unique.parquet"),
                        "metrics_path": str(HERE / "metrics" / f"{entry_id}.json"),
                        "genuine_path": str(HERE / "genuine_results" / f"{entry_id}.json"),
                    }
                )
    entries.sort(
        key=lambda row: (
            row["p_full"],
            row["mask_fraction"],
            row["training_seed"],
            row["generation_seed"],
        )
    )
    if len(entries) != 225 or len({row["entry_id"] for row in entries}) != 225:
        raise ValueError("Registry must contain exactly 225 unique streams")
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "window_implementation_protocol_id": WINDOW_PROTOCOL_ID,
        "expected_entries": 225,
        "cascade_attempts": 10_000,
        "distribution_valid_molecules": 10_000,
        "minimum_raw_attempts": 20_000,
        "reference_label": "validation",
        "training_seeds": [42, 43, 44],
        "generation_seeds": [42, 43, 44],
        "entries": entries,
    }


def prepare_entry(entry):
    raw_path = Path(entry["raw_pool_path"])
    manifest_path = raw_path.with_suffix(".manifest.json")
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get("complete") or manifest["raw_pool_sha256"] != sha256_file(raw_path):
        raise ValueError("Raw stream manifest is incomplete or checksum-mismatched")
    frame = pd.read_parquet(
        raw_path, columns=[entry["raw_column"], "training_seed", "generation_seed"]
    )
    if not frame["training_seed"].eq(entry["training_seed"]).all():
        raise ValueError("Training seed metadata mismatch")
    if not frame["generation_seed"].eq(entry["generation_seed"]).all():
        raise ValueError("Generation seed metadata mismatch")
    stream = [value if isinstance(value, str) else None for value in frame[entry["raw_column"]]]
    windows = prepare_windows(stream, TRAIN_SET, representation="safe")
    source = {
        "entry_id": entry["entry_id"],
        "raw_pool_path": str(raw_path),
        "raw_pool_sha256": sha256_file(raw_path),
        "raw_manifest_sha256": sha256_file(manifest_path),
        "raw_column": entry["raw_column"],
        "representation": "safe",
        "train_identity_sha256": TRAIN_SHA,
        "window_module_sha256": sha256_file(SOURCE / "two_window_metrics.py"),
        "protocol_id": PROTOCOL_ID,
    }
    output = Path(entry["prepared_dir"])
    temporary = output.with_name(output.name + f".tmp_{os.getpid()}")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    save_window_artifact(windows, temporary / "windows.parquet", source)
    pd.DataFrame({"canonical_smiles": windows.cascade_novel}).to_parquet(
        temporary / "novel_unique.parquet", index=False, compression="zstd"
    )
    counts = {
        **windows.counts(),
        **source,
        "condition_label": entry["condition_label"],
        "p_full": entry["p_full"],
        "mask_fraction": entry["mask_fraction"],
        "training_seed": entry["training_seed"],
        "generation_seed": entry["generation_seed"],
        "complete": True,
        "windows_sha256": sha256_file(temporary / "windows.parquet"),
        "novel_unique_sha256": sha256_file(temporary / "novel_unique.parquet"),
    }
    if counts["cascade_accounting_total"] != 10_000:
        raise ValueError("Cascade accounting identity failed")
    atomic_json(temporary / "counts.json", counts)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite prepared entry: {output}")
    temporary.replace(output)
    return counts


def main():
    global TRAIN_SET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    registry = build_registry()
    atomic_json(HERE / "experiment_registry.json", registry)
    train_path = DATA_DIR / "train.parquet"
    train = (
        pd.read_parquet(train_path, columns=["canonical_smiles"])
        .canonical_smiles.astype(str)
        .tolist()
    )
    if len(train) != 1_227_883 or sha256_lines(train) != TRAIN_SHA:
        raise ValueError("Full ordered TRAIN identities failed validation")
    TRAIN_SET = set(train)
    if len(TRAIN_SET) != len(train):
        raise ValueError("TRAIN identities unexpectedly contain duplicates")

    pending = [entry for entry in registry["entries"] if not Path(entry["counts_path"]).exists()]
    missing = [
        entry["raw_pool_path"] for entry in pending if not Path(entry["raw_pool_path"]).exists()
    ]
    if missing:
        raise FileNotFoundError(f"{len(missing)} raw streams are not ready")
    completed = len(registry["entries"]) - len(pending)
    failures = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("fork")
    ) as executor:
        futures = {executor.submit(prepare_entry, entry): entry for entry in pending}
        for future in as_completed(futures):
            entry = futures[future]
            try:
                counts = future.result()
                completed += 1
                print(
                    json.dumps(
                        {
                            "event": "prepared",
                            "entry_id": entry["entry_id"],
                            "n_stream_attempts": counts["n_stream_attempts"],
                            "n_valid": counts["n_valid"],
                            "distribution_end_attempt": counts["distribution_end_attempt"],
                            "completed": completed,
                        }
                    ),
                    flush=True,
                )
            except Exception as exc:
                failures.append(
                    {"entry_id": entry["entry_id"], "error": f"{type(exc).__name__}: {exc}"}
                )
    status = {
        "complete": completed == 225 and not failures,
        "completed_entries": completed,
        "expected_entries": 225,
        "failures": failures,
    }
    atomic_json(HERE / "preparation_status.json", status)
    if failures:
        raise RuntimeError(f"{len(failures)} window preparations failed")
    print(json.dumps(status), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
