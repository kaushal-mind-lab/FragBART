"""Seal complete two-window results and produce auditable comparison tables."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path = [p for p in sys.path if ".local" not in p]
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
METRICS = [
    "validity",
    "uniqueness",
    "novelty",
    "intdiv_mol",
    "intdiv_scaf",
    "train_recovery_count_per_10k",
    "yield_per_10k",
    "genuine_yield_per_10k",
    "near_duplicate_novel_count_per_10k",
    "kl_train",
    "raw_fcd_test",
    "n_invalid_attempts",
    "n_duplicate_valid",
    "n_empty_scaffold_observations",
    "distribution_end_attempt",
]
LABELS = {
    "fragbart_pfull060_mask075": "FragBART (0.60,0.75)",
    "fragbart_pfull060_mask060": "FragBART (0.60,0.60)",
    "safe_gpt_matched12": "SAFE-GPT",
    "self_bart_reconstructed": "SELF-BART reconstruction",
    "genmol_guacamol": "GenMol",
    "vae": "VAE",
    "aae": "AAE",
    "molgpt_native": "MolGPT",
    "smiles_lstm_native": "SMILES-LSTM",
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def numeric_summary(frame):
    rows = []
    for key, group in frame.groupby("model_key", sort=False):
        assert sorted(group.generation_seed.astype(int)) == [42, 43, 44, 45, 46]
        row = {"model_key": key, "model": LABELS[key], "n_generation_seeds": 5}
        for metric in METRICS:
            if metric not in group:
                continue
            values = group[metric].astype(float).tolist()
            assert len(values) == 5 and np.isfinite(values).all()
            mean, sd = statistics.mean(values), statistics.stdev(values)
            assert np.isclose(mean, group[metric].mean(), atol=1e-12, rtol=1e-12)
            assert np.isclose(sd, group[metric].std(ddof=1), atol=1e-12, rtol=1e-12)
            row[metric + "_mean"] = mean
            row[metric + "_sample_sd"] = sd
        rows.append(row)
    return pd.DataFrame(rows)


def render_text(summary):
    columns = [
        "validity",
        "uniqueness",
        "novelty",
        "intdiv_mol",
        "intdiv_scaf",
        "train_recovery_count_per_10k",
        "yield_per_10k",
        "genuine_yield_per_10k",
        "kl_train",
        "raw_fcd_test",
    ]
    lines = [
        "Mean +/- sample SD over five generation seeds (42-46).",
        "\t".join(["Model", *columns]),
    ]
    for _, row in summary.iterrows():
        cells = [row.model]
        for m in columns:
            d = 1 if m.endswith("per_10k") else 4
            cells.append(f"{row[m+'_mean']:.{d}f} +/- {row[m+'_sample_sd']:.{d}f}")
        lines.append("\t".join(cells))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    args = parser.parse_args()
    registry = json.loads((HERE / "experiment_registry.json").read_text())
    while True:
        pending = [
            e["entry_id"]
            for e in registry["entries"]
            if not Path(e["metrics_path"]).exists() or not Path(e["genuine_path"]).exists()
        ]
        failures = (
            list((HERE / "metrics/failures").glob("*.json"))
            if (HERE / "metrics/failures").exists()
            else []
        )
        if failures:
            raise RuntimeError(f"Scoring failures require resolution: {failures}")
        if not pending:
            break
        if not args.wait:
            raise RuntimeError(f"Incomplete experiment: {len(pending)} result pairs still pending")
        print(json.dumps({"event": "waiting", "pending": len(pending), "expected": 65}), flush=True)
        time.sleep(15)
    records = []
    audit = []
    for entry in registry["entries"]:
        metric = json.loads(Path(entry["metrics_path"]).read_text())
        genuine = json.loads(Path(entry["genuine_path"]).read_text())
        counts = json.loads(Path(entry["counts_path"]).read_text())
        assert metric["complete"] and genuine["complete"] and counts["complete"]
        assert metric["entry_id"] == genuine["entry_id"] == entry["entry_id"]
        assert (
            metric["raw_pool_sha256"] == genuine["raw_pool_sha256"] == sha(entry["raw_pool_path"])
        )
        assert counts["raw_pool_sha256"] == metric["raw_pool_sha256"]
        train_identity_sha = "5747fd76e1becfa6c6877061325ae19daf918cb82349b0acfe3fdba9b11a1764"
        assert (
            counts["train_identity_sha256"]
            == metric["train_identity_sha256"]
            == genuine["train_identity_sha256"]
            == train_identity_sha
        )
        assert metric["reference_artifacts"]["train_identity_sha256"] == train_identity_sha
        assert (
            metric["module_sha256"]
            == genuine["module_sha256"]
            == sha(HERE / "two_window_metrics.py")
        )
        assert counts["module_sha256"] == metric["module_sha256"]
        assert counts["windows_sha256"] == metric["windows_sha256"] == sha(entry["windows_path"])
        assert (
            counts["novel_unique_sha256"]
            == genuine["novel_unique_sha256"]
            == sha(entry["novel_unique_path"])
        )
        assert genuine["engine_source_sha256"] == sha(HERE / "exact_genuine_gpu.py")
        assert genuine["validation_sha256"] == sha(genuine["validation_path"])
        validation = json.loads(Path(genuine["validation_path"]).read_text())
        assert validation["complete"] and validation["pass"]
        for key in [
            "n_valid",
            "n_unique_valid",
            "n_novel_unique",
            "n_invalid_attempts",
            "n_duplicate_valid",
            "train_recovery_count_per_10k",
            "yield_per_10k",
            "distribution_end_attempt",
        ]:
            assert metric[key] == counts[key], (entry["entry_id"], key)
        assert metric["n_novel_unique"] == genuine["n_novel_unique"]
        assert genuine["full_train_fingerprint_count"] == 1227883
        assert genuine["threshold"] == 0.7
        flags = genuine["genuine_flags_ordered"]
        assert len(flags) == metric["n_novel_unique"]
        assert sum(flags) == genuine["genuine_yield_per_10k"]
        assert (
            genuine["genuine_yield_per_10k"] + genuine["near_duplicate_novel_count_per_10k"]
            == metric["yield_per_10k"]
        )
        assert metric["n_stream_attempts"] >= 20000
        assert metric["n_attempts"] == 10000
        assert (
            metric["n_fcd_gen_used"]
            == metric["n_kl_gen_used"]
            == metric["n_distribution_valid"]
            == 10000
        )
        assert metric["n_scaffold_observations"] == metric["n_valid"]
        assert (
            metric["n_empty_scaffold_observations"] + metric["n_nonempty_scaffold_observations"]
            == metric["n_valid"]
        )
        assert (
            metric["yield_per_10k"]
            + metric["train_recovery_count_per_10k"]
            + metric["n_duplicate_valid"]
            + metric["n_invalid_attempts"]
            == 10000
        )
        assert np.isclose(
            metric["validity"] * metric["uniqueness"] * metric["novelty"] * 10000,
            metric["yield_per_10k"],
            rtol=0,
            atol=1e-8,
        )
        row = {k: v for k, v in metric.items() if not isinstance(v, (dict, list))}
        row.update(
            {
                k: genuine[k]
                for k in [
                    "genuine_yield_per_10k",
                    "near_duplicate_novel_count_per_10k",
                    "full_train_fingerprint_count",
                ]
            }
        )
        row["model"] = LABELS[entry["model_key"]]
        records.append(row)
        audit.append(
            {
                "entry_id": entry["entry_id"],
                "accounting_sum": 10000,
                "distribution_size": 10000,
                "scaffold_population_equals_valid": True,
                "raw_sha256": sha(entry["raw_pool_path"]),
                "metrics_sha256": sha(entry["metrics_path"]),
                "genuine_sha256": sha(entry["genuine_path"]),
            }
        )
    assert len(records) == 65
    frame = pd.DataFrame(records)
    root = HERE / "results"
    root.mkdir(exist_ok=True)
    frame.to_csv(root / "per_seed.csv", index=False)
    census = [
        "entry_id",
        "model",
        "generation_seed",
        "yield_per_10k",
        "train_recovery_count_per_10k",
        "n_duplicate_valid",
        "n_invalid_attempts",
        "cascade_accounting_total",
        "distribution_end_attempt",
        "n_distribution_valid",
        "n_scaffold_observations",
        "n_valid",
    ]
    frame[census].to_csv(root / "cascade_and_window_audit.csv", index=False)
    conditions = [x for x in frame.condition_id.unique() if x != "shared_native_streams"]
    combined = []
    for condition in sorted(conditions):
        view = frame.loc[frame.condition_id.isin([condition, "shared_native_streams"])].copy()
        assert len(view) == 45
        view["comparison_condition"] = condition
        output = HERE / condition / "results"
        output.mkdir(parents=True, exist_ok=True)
        view.to_csv(output / "per_seed.csv", index=False)
        summary = numeric_summary(view)
        summary["comparison_condition"] = condition
        summary.to_csv(output / "summary.csv", index=False)
        (output / "results_table.txt").write_text(render_text(summary))
        for frag in ["fragbart_pfull060_mask075", "fragbart_pfull060_mask060"]:
            subset = summary.loc[
                ~summary.model_key.str.startswith("fragbart") | summary.model_key.eq(frag)
            ]
            assert len(subset) == 8
            subset.to_csv(output / (frag + "_eight_model_summary.csv"), index=False)
        combined.append(summary)
    summaries = pd.concat(combined, ignore_index=True)
    summaries.to_csv(root / "both_settings_summary.csv", index=False)
    gaps = []
    for condition in conditions:
        table = summaries.loc[summaries.comparison_condition.eq(condition)].set_index("model_key")
        for frag in ["fragbart_pfull060_mask075", "fragbart_pfull060_mask060"]:
            for baseline in ["safe_gpt_matched12", "self_bart_reconstructed"]:
                row = {
                    "condition": condition,
                    "FragBART_configuration": LABELS[frag],
                    "baseline": LABELS[baseline],
                }
                for metric in ["novelty", "genuine_yield_per_10k", "raw_fcd_test", "kl_train"]:
                    row["FragBART_minus_baseline_" + metric] = (
                        table.loc[frag, metric + "_mean"] - table.loc[baseline, metric + "_mean"]
                    )
                gaps.append(row)
    pd.DataFrame(gaps).to_csv(root / "fragbart_minus_baselines.csv", index=False)
    (root / "RESULTS.txt").write_text(
        "\n\n".join(
            str(condition)
            + "\n"
            + render_text(summaries.loc[summaries.comparison_condition.eq(condition)])
            for condition in sorted(conditions)
        )
    )
    seal = {
        "complete": True,
        "unique_model_seed_streams": 65,
        "raw_attempts": int(frame.n_stream_attempts.sum()),
        "all_cascade_accounting_sums_equal_10000": True,
        "all_distribution_sizes_equal_10000": True,
        "KL_and_FCD_retain_distribution_duplicates": True,
        "all_scaffold_counts_equal_cascade_valid": True,
        "genuine_yield_full_TRAIN": 1227883,
        "all_summaries_five_generation_seeds": True,
        "scaffold_empty_distances": {"empty_empty": 0, "empty_nonempty": 1},
        "source_sha256": {
            name: sha(HERE / name)
            for name in [
                "two_window_metrics.py",
                "inclusive_scaffold_diversity.py",
                "exact_genuine_gpu.py",
                "score_distribution_windows.py",
                "prepare_two_window_streams.py",
                "aggregate_results.py",
            ]
        },
        "generated_only_in_experiment_folder": True,
        "inputs": audit,
    }
    (HERE / "verification/aggregate_audit.json").write_text(json.dumps(seal, indent=2) + "\n")
    print(json.dumps({k: v for k, v in seal.items() if k != "inputs"}), flush=True)


if __name__ == "__main__":
    main()
