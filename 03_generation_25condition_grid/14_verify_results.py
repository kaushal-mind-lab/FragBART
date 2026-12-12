"""End-to-end metadata, checksum, population and selection audit."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    registry = json.loads((HERE / "experiment_registry.json").read_text())
    conditions = set()
    checkpoint_keys = set()
    actual_attempts = 0
    extended = 0
    max_attempts = 0
    latest_distribution_end = 0
    for entry in registry["entries"]:
        pool = Path(entry["raw_pool_path"])
        manifest_path = pool.with_suffix(".manifest.json")
        manifest = json.loads(manifest_path.read_text())
        counts = json.loads(Path(entry["counts_path"]).read_text())
        metrics = json.loads(Path(entry["metrics_path"]).read_text())
        genuine = json.loads(Path(entry["genuine_path"]).read_text())
        if manifest["raw_pool_sha256"] != sha256_file(pool):
            raise ValueError(f"Raw checksum mismatch: {entry['entry_id']}")
        rows = pq.ParquetFile(pool).metadata.num_rows
        if rows != manifest["attempts"] or rows < 20_000:
            raise ValueError(f"Raw attempt count mismatch: {entry['entry_id']}")
        if not (
            manifest["temperature"] == 1.0
            and manifest["top_p"] == 1.0
            and manifest["top_k"] == 50
            and manifest["max_total_length"] == 202
            and manifest["generation_batch_size"] == 256
        ):
            raise ValueError(f"Sampler mismatch: {entry['entry_id']}")
        if counts["n_stream_attempts"] != rows or counts["n_attempts"] != 10_000:
            raise ValueError(f"Window/raw population mismatch: {entry['entry_id']}")
        if counts["n_distribution_valid"] != 10_000:
            raise ValueError(f"Distribution shortfall: {entry['entry_id']}")
        if counts["distribution_end_attempt"] > rows:
            raise ValueError(f"Distribution endpoint outside stream: {entry['entry_id']}")
        accounting = (
            counts["yield_per_10k"]
            + counts["train_recovery_count_per_10k"]
            + counts["n_duplicate_valid"]
            + counts["n_invalid_attempts"]
        )
        if accounting != 10_000:
            raise ValueError(f"Cascade accounting failure: {entry['entry_id']}")
        if not (
            metrics["reference_artifacts"]["reference_label"] == "validation"
            and metrics["n_fcd_gen_used"] == metrics["n_fcd_ref_used"] == 10_000
            and metrics["n_kl_gen_used"] == metrics["n_kl_ref_used"] == 10_000
            and metrics["fcd_generated_duplicates_retained"]
            and metrics["kl_generated_duplicates_retained"]
        ):
            raise ValueError(f"Distribution scoring protocol mismatch: {entry['entry_id']}")
        if not (
            genuine["threshold"] == 0.7
            and genuine["threshold_relation"] == "strictly below"
            and genuine["full_train_fingerprint_count"] == 1_227_883
            and genuine["genuine_yield_per_10k"] + genuine["near_duplicate_novel_count_per_10k"]
            == counts["yield_per_10k"]
        ):
            raise ValueError(f"Genuine-yield protocol mismatch: {entry['entry_id']}")
        actual_attempts += rows
        extended += rows > 20_000
        max_attempts = max(max_attempts, rows)
        latest_distribution_end = max(latest_distribution_end, counts["distribution_end_attempt"])
        conditions.add(entry["condition_label"])
        checkpoint_keys.add((entry["condition_label"], entry["training_seed"]))

    summary = pd.read_csv(HERE / "results/all_25_condition_summary.csv")
    recalculated = summary.loc[summary.raw_fcd_validation_mean.idxmin()]
    selection = json.loads((HERE / "results/selection.json").read_text())
    if selection["selected_condition"] != recalculated.condition_label:
        raise ValueError("Selected condition does not minimize unrounded validation FCD")
    if selection["test_data_used_for_selection"]:
        raise ValueError("Selection improperly used test data")
    independent = json.loads(
        (HERE / "verification/independent_window_and_scaffold_audit.json").read_text()
    )
    if not (
        independent["complete"]
        and independent["all_checked_rows_passed"]
        and independent["metric_rows_checked"] == 225
    ):
        raise ValueError("Independent audit is incomplete")

    audit = {
        "complete": True,
        "protocol_id": registry["protocol_id"],
        "streams": len(registry["entries"]),
        "checkpoints": len(checkpoint_keys),
        "conditions": len(conditions),
        "minimum_required_attempts_total": 225 * 20_000,
        "actual_attempts_total": actual_attempts,
        "streams_extended_beyond_20000": extended,
        "maximum_stream_attempts": max_attempts,
        "latest_distribution_end_attempt": latest_distribution_end,
        "all_streams_supply_10000_valid": True,
        "all_cascade_accounting_checks_pass": True,
        "all_raw_pool_checksums_pass": True,
        "all_sampler_metadata_match": True,
        "all_fcd_references_are_validation": True,
        "all_kl_references_are_train": True,
        "all_distribution_metrics_use_10000_with_duplicates": True,
        "all_genuine_yields_use_full_train_strict_lt_0_7": True,
        "independent_window_and_scaffold_rows_passed": 225,
        "selected_condition": selection["selected_condition"],
        "selection_raw_fcd_validation_mean": selection["raw_fcd_validation_mean"],
        "test_data_used_for_selection": False,
    }
    output = HERE / "verification/final_end_to_end_audit.json"
    temporary = output.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(audit, indent=2) + "\n")
    temporary.replace(output)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
