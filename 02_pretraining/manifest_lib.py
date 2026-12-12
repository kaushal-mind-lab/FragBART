"""Derive run status from validated on-disk artifacts."""

import os
import json
import math
import hashlib
from pathlib import Path

DATA_ROOT = Path(os.environ["FRAGBART_DATA_ROOT"])
MANIFEST_PATH = DATA_ROOT / "FM" / "manifest.json"
VALID_PARQUET_PATH = (
    MANIFEST_PATH.parent / "data" / "safe" / "guacamol_v1_valid__safe_brics_noprefix.parquet"
)
TRAIN_PARQUET_PATH = (
    MANIFEST_PATH.parent / "data" / "safe" / "guacamol_v1_train__safe_brics_noprefix.parquet"
)

_file_hash_cache = {}

# Metrics required for a scientifically complete validation replicate.
REQUIRED_METRICS_VALIDATION = [
    "validity",
    "uniqueness",
    "novelty_vs_train",
    "internal_diversity",
    "raw_fcd_vs_validation",
    "guacamol_fcd_score_vs_validation",
    "fm_composite_score",
]
# The composite score is a validation-only selection statistic.
REQUIRED_METRICS_TEST = [
    "validity",
    "uniqueness",
    "novelty_vs_train",
    "internal_diversity",
    "raw_fcd_vs_test",
    "guacamol_fcd_score_vs_test",
]


def _is_finite_number(x):
    """Return whether ``x`` is a finite, non-boolean number."""
    if isinstance(x, bool):
        return False
    if not isinstance(x, (int, float)):
        return False
    return math.isfinite(x)


def _check_required_metrics(aggregate, required_metrics, expected_seeds):
    """Validate finite per-seed metrics and consistent aggregate statistics."""
    expected_seed_set = {int(s) for s in expected_seeds}
    for key in required_metrics:
        entry = aggregate.get(key)
        if entry is None:
            return False, f"required metric {key!r} missing from aggregate"
        if not _is_finite_number(entry.get("mean")):
            return False, f"metric {key!r} has non-finite or missing 'mean': {entry.get('mean')!r}"
        if not _is_finite_number(entry.get("std")):
            return False, f"metric {key!r} has non-finite or missing 'std': {entry.get('std')!r}"
        if entry.get("n") != len(expected_seeds):
            return False, f"metric {key!r} has n={entry.get('n')}, expected {len(expected_seeds)}"
        values_by_seed = entry.get("values_by_seed", {})
        try:
            seed_set = {int(s) for s in values_by_seed}
        except (TypeError, ValueError):
            return False, f"metric {key!r} has malformed values_by_seed keys"
        if seed_set != expected_seed_set:
            return (
                False,
                f"metric {key!r} values_by_seed covers {sorted(seed_set)}, expected {sorted(expected_seed_set)}",
            )
        seed_values = []
        for seed_key, seed_val in values_by_seed.items():
            if not _is_finite_number(seed_val):
                return (
                    False,
                    f"metric {key!r} has non-finite value for seed {seed_key!r}: {seed_val!r}",
                )
            seed_values.append(float(seed_val))
        recomputed_mean = sum(seed_values) / len(seed_values)
        if abs(recomputed_mean - float(entry["mean"])) > 1e-6 * max(1.0, abs(recomputed_mean)):
            return False, (
                f"metric {key!r} reported mean={entry['mean']} does not match its own "
                f"values_by_seed (recomputed mean={recomputed_mean})"
            )
        if len(seed_values) > 1:
            m = recomputed_mean
            recomputed_std = (
                sum((v - m) ** 2 for v in seed_values) / (len(seed_values) - 1)
            ) ** 0.5
            if abs(recomputed_std - float(entry["std"])) > 1e-6 * max(1.0, abs(recomputed_std)):
                return False, (
                    f"metric {key!r} reported std={entry['std']} does not match its own "
                    f"values_by_seed (recomputed std={recomputed_std})"
                )
    return True, "ok"


def config_hash_of(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def checkpoint_weights_path(checkpoint_dir):
    """Return the preferred checkpoint weight path, if present."""
    for candidate in ("model.safetensors", "pytorch_model.bin"):
        p = Path(checkpoint_dir) / candidate
        if p.is_file():
            return p
    return None


def sha256_of_file(path):
    """Hash a file, caching by path, modification time, and size."""
    path = str(path)
    st = Path(path).stat()
    cache_key = (path, st.st_mtime_ns, st.st_size)
    if cache_key in _file_hash_cache:
        return _file_hash_cache[cache_key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _file_hash_cache[cache_key] = digest
    return digest


def load_manifest():
    """Load the full experiment manifest."""
    with open(MANIFEST_PATH) as f:
        return json.load(f)


def load_runs():
    """Load per-run manifest records."""
    return load_manifest()["runs"]


def load_provenance():
    return load_manifest()["data_provenance"]


def run_meta_path(row):
    return Path(row["output_dir_best"]) / "run_meta.json"


def replicate_summary_path(row):
    return Path(row["output_dir_best"]).parent / "replicate_summary.json"


def _all_finite(obj):
    """Return whether every floating-point leaf is finite."""
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    if isinstance(obj, float):
        return math.isfinite(obj)
    return True


def training_status(row):
    """Return training state and supporting detail."""
    p = run_meta_path(row)
    if not p.is_file():
        return "pending", "no run_meta.json yet"
    try:
        with open(p) as f:
            meta = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        return "failed", f"run_meta.json exists but failed to parse: {e}"

    selected_path = meta.get("selected_checkpoint_path")
    if selected_path is None:
        return "failed", "run_meta.json has no selected_checkpoint_path"
    if not Path(selected_path).is_dir():
        return "failed", f"selected_checkpoint_path does not exist on disk: {selected_path}"

    # Both selected and exported checkpoints must contain weights.
    for candidate_dir in (Path(selected_path), Path(row["output_dir_best"])):
        if checkpoint_weights_path(candidate_dir) is None:
            return (
                "failed",
                f"{candidate_dir} has no model weights file (model.safetensors/pytorch_model.bin)",
            )

    step = meta.get("selected_checkpoint_global_step")
    if step is None or step <= 0:
        return "failed", f"selected_checkpoint_global_step missing or non-positive: {step}"

    embedded_cfg = meta.get("config")
    if embedded_cfg is None:
        return "failed", "run_meta.json has no embedded 'config' block"
    actual_hash = config_hash_of(embedded_cfg)
    expected_hash = row.get("config_hash")
    if expected_hash is not None and actual_hash != expected_hash:
        return "failed", (
            f"config_hash mismatch: run_meta.json's embedded config hashes to "
            f"{actual_hash}, manifest expects {expected_hash} for {row['run_id']}"
        )

    # Dataset fingerprints are mandatory completion evidence.
    for key in ("DATA_TRAIN_PARQUET", "DATA_VALID_PARQUET"):
        path = embedded_cfg.get(key)
        expected_sha_key = f"{key}_SHA256"
        expected_sha = embedded_cfg.get(expected_sha_key)
        if path is None or expected_sha is None:
            return "failed", (
                f"run_meta.json's embedded config is missing {key} and/or {expected_sha_key} -- "
                f"dataset fingerprinting cannot be performed for this run, so it cannot be "
                f"trusted as 'completed'."
            )
        if not Path(path).is_file():
            return "failed", f"{key} referenced by run_meta.json no longer exists on disk: {path}"
        actual_sha = sha256_of_file(path)
        if actual_sha != expected_sha:
            return "failed", (
                f"DATASET FINGERPRINT MISMATCH for {key}: on-disk file {path} now hashes to "
                f"{actual_sha}, but this run's own config recorded {expected_sha} at training "
                f"time -- the training data has changed since this checkpoint was trained."
            )

    return "completed", meta


def validate_selected_checkpoint(row):
    """Return checkpoint validity in boolean form."""
    state, meta_or_detail = training_status(row)
    if state != "completed":
        return False, f"training not completed for {row['run_id']}: {meta_or_detail}"
    return True, meta_or_detail


def generation_status(row):
    """Return generation state after protocol and provenance validation."""
    p = replicate_summary_path(row)
    if not p.is_file():
        return "pending", "no replicate_summary.json yet"
    try:
        with open(p) as f:
            summary = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        return "failed", f"replicate_summary.json exists but failed to parse: {e}"

    if not _all_finite(summary):
        return (
            "failed",
            "replicate_summary.json contains a non-finite (NaN/Inf) value somewhere in its metrics",
        )

    gen_seeds = row["gen_seeds"]
    complete_seeds = summary.get("complete_seeds", [])
    if sorted(complete_seeds) != sorted(gen_seeds):
        return "failed", f"complete_seeds={sorted(complete_seeds)} != expected {sorted(gen_seeds)}"
    if summary.get("checkpoint_path") != row["output_dir_best"]:
        return (
            "failed",
            f"checkpoint_path mismatch: {summary.get('checkpoint_path')} != {row['output_dir_best']}",
        )
    if summary.get("fcd_reference_seed") != row["fcd_reference_seed"]:
        return "failed", f"fcd_reference_seed mismatch: {summary.get('fcd_reference_seed')}"

    # Bind the replicate to checkpoint bytes, not only its path.
    recorded_weights_sha = summary.get("checkpoint_weights_sha256")
    if not recorded_weights_sha:
        return "failed", "replicate_summary.json has no checkpoint_weights_sha256 recorded"
    current_weights_path = checkpoint_weights_path(row["output_dir_best"])
    if current_weights_path is None:
        return "failed", f"no weight file found at {row['output_dir_best']}"
    current_weights_sha = sha256_of_file(current_weights_path)
    if current_weights_sha != recorded_weights_sha:
        return "failed", (
            f"CHECKPOINT WEIGHTS MISMATCH: current weights at {current_weights_path} hash to "
            f"{current_weights_sha}, but this replicate was generated from weights hashing to "
            f"{recorded_weights_sha} -- the checkpoint has changed since generation."
        )

    # Bind the replicate to the validation parquet bytes.
    recorded_ref_sha = summary.get("reference_parquet_sha256")
    if not recorded_ref_sha:
        return "failed", "replicate_summary.json has no reference_parquet_sha256 recorded"
    if not VALID_PARQUET_PATH.is_file():
        return "failed", f"validation parquet not found at {VALID_PARQUET_PATH}"
    current_ref_sha = sha256_of_file(VALID_PARQUET_PATH)
    if current_ref_sha != recorded_ref_sha:
        return "failed", (
            f"VALIDATION PARQUET FINGERPRINT MISMATCH: current file hashes to {current_ref_sha}, "
            f"but this replicate was generated against a validation parquet hashing to "
            f"{recorded_ref_sha}."
        )

    # Reject summaries from older generation protocols.
    if summary.get("reference_label") != "validation":
        return (
            "failed",
            f"reference_label mismatch: expected 'validation', got {summary.get('reference_label')!r}",
        )
    if summary.get("n_attempts_per_seed") != row["n_generate_attempts"]:
        return "failed", (
            f"n_attempts_per_seed mismatch: summary has {summary.get('n_attempts_per_seed')}, "
            f"manifest expects {row['n_generate_attempts']}"
        )
    if summary.get("n_valid_target_per_seed") != row["n_valid_for_fcd"]:
        return "failed", (
            f"n_valid_target_per_seed mismatch: summary has {summary.get('n_valid_target_per_seed')}, "
            f"manifest expects {row['n_valid_for_fcd']}"
        )

    # Require the full valid-molecule target for every seed.
    per_seed_protocol = summary.get("per_seed_protocol", {})
    for seed in gen_seeds:
        proto = per_seed_protocol.get(str(seed)) or per_seed_protocol.get(seed)
        if proto is None:
            return "failed", f"no per_seed_protocol entry for seed {seed}"
        if proto.get("hit_attempt_cap_without_reaching_target", True):
            return "failed", f"seed {seed} hit the attempt cap without reaching the valid target"
        if proto.get("n_valid_collected_phase2") != row["n_valid_for_fcd"]:
            return "failed", (
                f"seed {seed} collected {proto.get('n_valid_collected_phase2')} valid molecules, "
                f"expected exactly {row['n_valid_for_fcd']}"
            )

    # Require every scientific metric for every seed.
    metrics_ok, metrics_detail = _check_required_metrics(
        summary.get("aggregate", {}), REQUIRED_METRICS_VALIDATION, gen_seeds
    )
    if not metrics_ok:
        return "failed", metrics_detail

    identity_checks = [
        ("run_id", summary.get("run_id"), row["run_id"]),
        ("mask_fraction", summary.get("mask_fraction"), row["mask_fraction"]),
        ("p_full", summary.get("p_full"), row["p_full"]),
    ]
    for field, actual, expected in identity_checks:
        if actual != expected:
            return (
                "failed",
                f"replicate_summary.json {field} mismatch: {actual!r} != manifest's {expected!r}",
            )

    t_state, t_detail = training_status(row)
    if t_state != "completed":
        return (
            "failed",
            f"training for {row['run_id']} is no longer 'completed' ({t_state}: {t_detail})",
        )
    current_step = t_detail.get("selected_checkpoint_global_step")
    summary_step = summary.get("selected_checkpoint_global_step")
    if summary_step != current_step:
        return "failed", (
            f"selected_checkpoint_global_step mismatch: replicate_summary.json says "
            f"{summary_step}, current run_meta.json says {current_step}"
        )

    return "completed", summary


def validate_test_replicate_summary(
    summary, row, condition_label, expected_test_parquet_sha256=None
):
    """Validate cached test metrics, protocol, identity, and provenance."""
    if not _all_finite(summary):
        return False, "test_replicate_summary.json contains a non-finite (NaN/Inf) value"
    if summary.get("run_id") != row["run_id"]:
        return False, f"run_id mismatch: {summary.get('run_id')!r} != {row['run_id']!r}"
    if summary.get("train_seed") != row["train_seed"]:
        return False, f"train_seed mismatch: {summary.get('train_seed')!r} != {row['train_seed']!r}"
    if summary.get("condition_label") != condition_label:
        return (
            False,
            f"condition_label mismatch: {summary.get('condition_label')!r} != {condition_label!r}",
        )
    if summary.get("checkpoint_path") != row["output_dir_best"]:
        return (
            False,
            f"checkpoint_path mismatch: {summary.get('checkpoint_path')!r} != {row['output_dir_best']!r}",
        )
    if sorted(summary.get("complete_seeds", [])) != sorted(row["gen_seeds"]):
        return (
            False,
            f"complete_seeds mismatch: {summary.get('complete_seeds')} != {row['gen_seeds']}",
        )
    if summary.get("reference_label") != "test":
        return (
            False,
            f"reference_label mismatch: expected 'test', got {summary.get('reference_label')!r}",
        )
    if summary.get("fcd_reference_seed") != row["fcd_reference_seed"]:
        return (
            False,
            f"fcd_reference_seed mismatch: {summary.get('fcd_reference_seed')!r} != {row['fcd_reference_seed']!r}",
        )
    if summary.get("n_attempts_per_seed") != row["n_generate_attempts"]:
        return False, (
            f"n_attempts_per_seed mismatch: {summary.get('n_attempts_per_seed')} != "
            f"{row['n_generate_attempts']}"
        )
    if summary.get("n_valid_target_per_seed") != row["n_valid_for_fcd"]:
        return False, (
            f"n_valid_target_per_seed mismatch: {summary.get('n_valid_target_per_seed')} != "
            f"{row['n_valid_for_fcd']}"
        )

    # Bind the summary to checkpoint bytes.
    recorded_weights_sha = summary.get("checkpoint_weights_sha256")
    if not recorded_weights_sha:
        return False, "test_replicate_summary.json has no checkpoint_weights_sha256 recorded"
    current_weights_path = checkpoint_weights_path(row["output_dir_best"])
    if current_weights_path is None:
        return False, f"no weight file found at {row['output_dir_best']}"
    current_weights_sha = sha256_of_file(current_weights_path)
    if current_weights_sha != recorded_weights_sha:
        return False, (
            f"CHECKPOINT WEIGHTS MISMATCH: current weights at {current_weights_path} hash to "
            f"{current_weights_sha}, but this TEST replicate was generated from weights hashing "
            f"to {recorded_weights_sha} -- the checkpoint has changed since generation."
        )

    # Bind the summary to test parquet bytes.
    if expected_test_parquet_sha256 is not None:
        recorded_ref_sha = summary.get("reference_parquet_sha256")
        if not recorded_ref_sha:
            return False, "test_replicate_summary.json has no reference_parquet_sha256 recorded"
        if recorded_ref_sha != expected_test_parquet_sha256:
            return False, (
                f"TEST PARQUET FINGERPRINT MISMATCH: this summary was generated against a test "
                f"parquet hashing to {recorded_ref_sha}, but the current TEST parquet hashes to "
                f"{expected_test_parquet_sha256}."
            )
    per_seed_protocol = summary.get("per_seed_protocol", {})
    for seed in row["gen_seeds"]:
        proto = per_seed_protocol.get(str(seed)) or per_seed_protocol.get(seed)
        if proto is None:
            return False, f"no per_seed_protocol entry for seed {seed}"
        if proto.get("hit_attempt_cap_without_reaching_target", True):
            return False, f"seed {seed} hit the attempt cap without reaching the valid target"
        if proto.get("n_valid_collected_phase2") != row["n_valid_for_fcd"]:
            return False, (
                f"seed {seed} collected {proto.get('n_valid_collected_phase2')} valid molecules, "
                f"expected exactly {row['n_valid_for_fcd']}"
            )

    metrics_ok, metrics_detail = _check_required_metrics(
        summary.get("aggregate", {}), REQUIRED_METRICS_TEST, row["gen_seeds"]
    )
    if not metrics_ok:
        return False, metrics_detail

    return True, "ok"


def validation_evidence_fingerprint(runs):
    """Fingerprint all validation evidence, or return ``None`` if incomplete."""
    entries = []
    for row in sorted(runs, key=lambda r: r["run_id"]):
        p = replicate_summary_path(row)
        if not p.is_file():
            return None
        entries.append({"run_id": row["run_id"], "file_sha256": sha256_of_file(p)})
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def status_report():
    """Build a read-only status report for all manifest runs."""
    runs = load_runs()
    report = []
    for row in runs:
        t_state, t_detail = training_status(row)
        g_state, g_detail = (
            generation_status(row)
            if t_state == "completed"
            else ("blocked", "training not complete")
        )
        report.append(
            {
                "run_id": row["run_id"],
                "condition_label": row["condition_label"],
                "train_seed": row["train_seed"],
                "training_state": t_state,
                "generation_state": g_state,
            }
        )
    return report
