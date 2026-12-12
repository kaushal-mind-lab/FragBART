"""Watch all 65 raw streams and atomically prepare both prescribed windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time

sys.path = [p for p in sys.path if ".local" not in p]
import pandas as pd
import pyarrow.parquet as pq
from two_window_metrics import prepare_windows, save_window_artifact, sha256_lines, PROTOCOL_ID

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TRAIN_SET = None
TRAIN_SHA = "5747fd76e1becfa6c6877061325ae19daf918cb82349b0acfe3fdba9b11a1764"


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def build_registry():
    entries = []
    for top_p, top_k in ((0.95, 0), (1.0, 50)):
        condition = f"temperature_1.0_top_p_{top_p}_top_k_{top_k}_max_length_202_batch_256"
        for model in (
            "fragbart_pfull060_mask075",
            "fragbart_pfull060_mask060",
            "safe_gpt_matched12",
            "self_bart_reconstructed",
        ):
            representation = "selfies" if model == "self_bart_reconstructed" else "safe"
            for seed in range(42, 47):
                entries.append(
                    _entry(
                        condition,
                        model,
                        seed,
                        HERE / condition / "pools" / model / f"gen_seed_{seed}_raw_stream.parquet",
                        "raw_" + representation,
                        representation,
                        {
                            "temperature": 1.0,
                            "top_p": top_p,
                            "top_k": top_k,
                            "max_total_length": 202,
                            "generation_batch_size": 256,
                        },
                    )
                )
    for model in ("genmol_guacamol", "vae", "aae", "molgpt_native", "smiles_lstm_native"):
        representation = "safe" if model == "genmol_guacamol" else "smiles"
        for seed in range(42, 47):
            entries.append(
                _entry(
                    "shared_native_streams",
                    model,
                    seed,
                    HERE
                    / "shared_native_streams/pools"
                    / model
                    / f"gen_seed_{seed}_raw_pool_20000.parquet",
                    "raw_safe" if representation == "safe" else "raw_smiles",
                    representation,
                    {"sampling_policy": "model-specific documented native sampler"},
                )
            )
    assert len(entries) == 65 and len({e["entry_id"] for e in entries}) == 65
    return {
        "schema_version": 1,
        "protocol_id": PROTOCOL_ID,
        "expected_entries": 65,
        "cascade_attempts": 10000,
        "distribution_valid_molecules": 10000,
        "minimum_raw_attempts": 20000,
        "generation_seeds": list(range(42, 47)),
        "entries": entries,
    }


def _entry(condition, model, seed, path, column, representation, sampling):
    key = f"{condition}__{model}__seed_{seed}"
    prepared = HERE / "prepared_windows" / key
    return {
        "entry_id": key,
        "condition_id": condition,
        "model_key": model,
        "generation_seed": seed,
        "raw_pool_path": str(path),
        "raw_column": column,
        "representation": representation,
        "sampling": sampling,
        "prepared_dir": str(prepared),
        "windows_path": str(prepared / "windows.parquet"),
        "counts_path": str(prepared / "counts.json"),
        "novel_unique_path": str(prepared / "novel_unique.parquet"),
        "metrics_path": str(HERE / "metrics" / (key + ".json")),
        "genuine_path": str(HERE / "genuine_results" / (key + ".json")),
    }


def prepare_entry(entry):
    raw_path = Path(entry["raw_pool_path"])
    available = set(pq.ParquetFile(raw_path).schema_arrow.names)
    optional = [
        c
        for c in ("generation_seed", "representation", "uses_bracket_safe", "checkpoint_sha256")
        if c in available
    ]
    frame = pd.read_parquet(raw_path, columns=[entry["raw_column"], *optional])
    if "generation_seed" in frame and not frame.generation_seed.eq(entry["generation_seed"]).all():
        raise ValueError("Generation seed metadata disagrees with registered seed")
    bracket = False
    if "uses_bracket_safe" in frame:
        if frame.uses_bracket_safe.nunique(dropna=False) != 1:
            raise ValueError("Mixed bracket-SAFE flags in one stream")
        bracket = bool(frame.uses_bracket_safe.iloc[0])
    if "representation" in frame and str(frame.representation.iloc[0]).upper() == "BRACKET_SAFE":
        bracket = True
    stream = [value if isinstance(value, str) else None for value in frame[entry["raw_column"]]]
    windows = prepare_windows(
        stream, TRAIN_SET, representation=entry["representation"], bracket_safe=bracket
    )
    source = {
        "entry_id": entry["entry_id"],
        "raw_pool_path": str(raw_path),
        "raw_pool_sha256": file_sha(raw_path),
        "raw_column": entry["raw_column"],
        "representation": entry["representation"],
        "bracket_safe": bracket,
        "train_identity_sha256": TRAIN_SHA,
        "module_sha256": file_sha(HERE / "two_window_metrics.py"),
    }
    output = Path(entry["prepared_dir"])
    temp = output.with_name(output.name + f".tmp_{os.getpid()}")
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir(parents=True)
    save_window_artifact(windows, temp / "windows.parquet", source)
    pd.DataFrame({"canonical_smiles": windows.cascade_novel}).to_parquet(
        temp / "novel_unique.parquet", index=False, compression="zstd"
    )
    counts = {
        **windows.counts(),
        **source,
        "condition_id": entry["condition_id"],
        "model_key": entry["model_key"],
        "generation_seed": entry["generation_seed"],
        "complete": True,
        "protocol_id": PROTOCOL_ID,
        "windows_sha256": file_sha(temp / "windows.parquet"),
        "novel_unique_sha256": file_sha(temp / "novel_unique.parquet"),
    }
    atomic_json(temp / "counts.json", counts)
    if output.exists():
        raise FileExistsError(f"Refusing to replace already prepared window: {output}")
    temp.replace(output)
    return counts


def main():
    global TRAIN_SET
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--wait-seconds", type=int, default=7200)
    parser.add_argument("--registry-only", action="store_true")
    args = parser.parse_args()
    registry = build_registry()
    atomic_json(HERE / "experiment_registry.json", registry)
    if args.registry_only:
        print("Registry ready:65 entries", flush=True)
        return
    train = (
        pd.read_parquet(ROOT / "data/train.parquet", columns=["canonical_smiles"])
        .canonical_smiles.astype(str)
        .tolist()
    )
    if len(train) != 1227883 or sha256_lines(train) != TRAIN_SHA:
        raise ValueError("Full ordered TRAIN identities failed validation")
    TRAIN_SET = set(train)
    if len(TRAIN_SET) != len(train):
        raise ValueError("TRAIN unexpectedly contains duplicate identities")
    pending = {e["entry_id"]: e for e in registry["entries"] if not Path(e["counts_path"]).exists()}
    complete = {e["entry_id"] for e in registry["entries"] if Path(e["counts_path"]).exists()}
    failures = {}
    futures = {}
    deadline = time.monotonic() + args.wait_seconds
    start = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=mp.get_context("fork")
    ) as executor:
        while pending or futures:
            for key, entry in list(pending.items()):
                if len(futures) >= args.workers:
                    break
                if not Path(entry["raw_pool_path"]).exists():
                    continue
                futures[executor.submit(prepare_entry, entry)] = entry
                del pending[key]
            for future, entry in list(futures.items()):
                if not future.done():
                    continue
                del futures[future]
                try:
                    counts = future.result()
                    complete.add(entry["entry_id"])
                    print(
                        json.dumps(
                            {
                                "event": "prepared",
                                "entry_id": entry["entry_id"],
                                "n_valid": counts["n_valid"],
                                "distribution_end_attempt": counts["distribution_end_attempt"],
                                "completed": len(complete),
                            }
                        ),
                        flush=True,
                    )
                except Exception as exc:
                    failure = {
                        "entry_id": entry["entry_id"],
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    failures[entry["entry_id"]] = failure
                    atomic_json(
                        HERE / "preparation_failures" / (entry["entry_id"] + ".json"), failure
                    )
                    print(json.dumps({"event": "preparation_failed", **failure}), flush=True)
            status = {
                "complete": len(complete) == 65 and not failures,
                "completed_entries": len(complete),
                "expected_entries": 65,
                "pending_raw_streams": len(pending),
                "active_workers": len(futures),
                "failures": list(failures.values()),
                "elapsed_seconds": round(time.monotonic() - start, 3),
            }
            atomic_json(HERE / "preparation_status.json", status)
            if pending and time.monotonic() >= deadline:
                raise TimeoutError("Waiting for raw streams exceeded deadline")
            if pending or futures:
                time.sleep(1)
    if failures:
        raise RuntimeError(
            f"{len(failures)} window preparations failed; inspect preparation_failures"
        )
    print(json.dumps({"event": "all_windows_prepared", **status}), flush=True)


if __name__ == "__main__":
    main()
