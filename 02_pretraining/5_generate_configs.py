"""Generate the 75-run pretraining matrix and provenance manifest."""

import os
import json
import hashlib
import argparse
import importlib.metadata as _im
from pathlib import Path

import yaml

DATA_ROOT = Path(os.environ["FRAGBART_DATA_ROOT"])
FM_ROOT = DATA_ROOT / "FM"
SCRIPTS_DIR = FM_ROOT / "scripts"
CONFIG_OUT_DIR = SCRIPTS_DIR / "configs"
RUN_OUT_ROOT = FM_ROOT / "runs"
MANIFEST_PATH = FM_ROOT / "manifest.json"
SAFE_DIR = FM_ROOT / "data" / "safe"

ARM = "fragment"
EVAL_SEED = 42
TRAIN_SEEDS = [42, 43, 44]
GEN_SEEDS = [42, 43, 44]
FCD_REFERENCE_SEED = 42
N_GENERATE_ATTEMPTS = 10_000  # Fixed attempts for validity and uniqueness.
N_VALID_FOR_FCD = 10_000  # Valid molecules required for literature-aligned FCD.

TOKENIZER_NAME = "datamol-io/safe-gpt"
TOKENIZER_REVISION = "3d5fa0988383e898d5ac5db7cd52bf715bc37061"

P_FULL_VALUES = [0.00, 0.15, 0.35, 0.50, 0.60]
MASK_FRACTION_VALUES = [0.15, 0.30, 0.50, 0.60, 0.75]


def condition_label_for(p_full, mask_fraction):
    return f"pfull{int(round(p_full * 100)):03d}_mask{int(round(mask_fraction * 100)):03d}"


CONDITIONS = [
    (condition_label_for(p_full, mask_fraction), mask_fraction, p_full)
    for p_full in P_FULL_VALUES
    for mask_fraction in MASK_FRACTION_VALUES
]


def _require(path, message):
    if not Path(path).is_file():
        raise RuntimeError(f"Prerequisite missing: {path}\n  {message}")


def _load_json(path):
    with open(path) as f:
        return json.load(f)


def _sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_prerequisites(acknowledge_pfull_zero_collapse=False):
    _require(
        FM_ROOT / "data" / "raw" / "raw_data_verification.json", "run 0_verify_raw_data.py first"
    )
    _require(FM_ROOT / "data" / "splits" / "splits_audit.json", "run 1_prepare_splits.py first")
    for split_name in ("train", "valid", "test"):
        _require(
            SAFE_DIR / f"guacamol_v1_{split_name}__safe_brics_noprefix.stats.json",
            f"run 2_convert_to_safe.py first (missing {split_name} SAFE conversion)",
        )
    _require(SAFE_DIR / "post_safe_overlap_audit.json", "run 3_audit_post_safe_overlap.py first")
    post_safe_audit = _load_json(SAFE_DIR / "post_safe_overlap_audit.json")
    assert post_safe_audit[
        "all_clean"
    ], "3_audit_post_safe_overlap.py found cross-split leakage -- do not generate configs on top of that"
    assert post_safe_audit.get(
        "within_split_clean", False
    ), "3_audit_post_safe_overlap.py found unexpected within-split duplicates -- do not generate configs on top of that"
    for split_name, check in post_safe_audit.get("parquet_hash_verification", {}).items():
        assert check.get(
            "match"
        ), f"3_audit_post_safe_overlap.py recorded a parquet fingerprint mismatch for {split_name} -- re-run stage 2/03"
    _require(SAFE_DIR / "fragment_budget_audit.json", "run 4_audit_fragment_budgets.py first")
    fragment_budget_audit = _load_json(SAFE_DIR / "fragment_budget_audit.json")

    # Bind the stage 4 audit to the current train parquet.
    train_stats = _load_json(SAFE_DIR / "guacamol_v1_train__safe_brics_noprefix.stats.json")
    expected_train_sha = train_stats["output_sha256"]
    train_parquet_path = train_stats["output_path"]
    if not Path(train_parquet_path).is_file():
        raise RuntimeError(
            f"train parquet not found: {train_parquet_path} -- re-run 2_convert_to_safe.py"
        )
    live_train_sha = _sha256_of_file(train_parquet_path)
    assert live_train_sha == expected_train_sha, (
        f"train parquet {train_parquet_path} currently hashes to {live_train_sha}, but "
        f"2_convert_to_safe.py's stats.json recorded {expected_train_sha} -- the file has changed "
        f"since conversion; re-run 2_convert_to_safe.py."
    )
    assert fragment_budget_audit.get("train_parquet_sha256") == live_train_sha, (
        f"4_audit_fragment_budgets.py audited a train parquet that no longer matches the current one "
        f"(audit sha256={fragment_budget_audit.get('train_parquet_sha256')!r}, current sha256="
        f"{live_train_sha!r}) -- re-run 2_convert_to_safe.py then 4_audit_fragment_budgets.py."
    )
    assert fragment_budget_audit.get("max_len") == SHARED_BASE["MAX_LEN"], (
        f"4_audit_fragment_budgets.py used MAX_LEN={fragment_budget_audit.get('max_len')}, "
        f"but this pipeline's MAX_LEN={SHARED_BASE['MAX_LEN']} -- re-run stage 4."
    )
    assert set(fragment_budget_audit.get("mask_fractions_audited", [])) == set(
        MASK_FRACTION_VALUES
    ), (
        f"4_audit_fragment_budgets.py audited mask fractions {fragment_budget_audit.get('mask_fractions_audited')}, "
        f"but this pipeline's grid uses {MASK_FRACTION_VALUES} -- re-run stage 4."
    )
    assert set(fragment_budget_audit.get("train_seeds_audited", [])) == set(TRAIN_SEEDS), (
        f"4_audit_fragment_budgets.py audited train seeds {fragment_budget_audit.get('train_seeds_audited')}, "
        f"but this pipeline uses {TRAIN_SEEDS} -- re-run stage 4."
    )
    assert fragment_budget_audit.get("tokenizer_revision") == TOKENIZER_REVISION, (
        f"4_audit_fragment_budgets.py used tokenizer_revision={fragment_budget_audit.get('tokenizer_revision')!r}, "
        f"but this pipeline pins {TOKENIZER_REVISION!r} -- re-run stage 4."
    )

    # Gate full-mask collapse and zero-content passthrough at p_full=0.
    structural = fragment_budget_audit.get("pfull_zero_structural_collapse_check", {})
    collapse_found = structural.get("structurally_capable_of_collapsing_to_bos_mask_eos", True)
    passthrough_found = structural.get("structurally_capable_of_unmasked_passthrough", True)
    if (collapse_found or passthrough_found) and not acknowledge_pfull_zero_collapse:
        raise RuntimeError(
            f"p_full=0 STRUCTURAL COLLAPSE GATE: stage 4 found "
            f"{structural.get('n_single_fragment_molecules', '?')} single-non-empty-fragment molecules "
            f"(CAN collapse to [BOS,MASK,EOS] even at p_full=0) and "
            f"{structural.get('n_degenerate_zero_content_molecules', '?')} degenerate zero-content "
            f"molecules (pass through UNMASKED as [BOS,EOS], a different but also-consequential case). "
            f"Review data/safe/fragment_budget_audit.json, decide how to handle this (e.g. exclude these "
            f"molecules from training, or accept the count as negligible and proceed), and only then "
            f"re-run with --acknowledge_pfull_zero_collapse to confirm that decision was made "
            f"deliberately, not skipped."
        )


def gather_provenance():
    raw_verif = _load_json(FM_ROOT / "data" / "raw" / "raw_data_verification.json")
    splits_audit_path = FM_ROOT / "data" / "splits" / "splits_audit.json"
    splits_audit = _load_json(splits_audit_path)
    splits_audit_hash = hashlib.sha256(splits_audit_path.read_bytes()).hexdigest()

    safe_stats = {
        s: _load_json(SAFE_DIR / f"guacamol_v1_{s}__safe_brics_noprefix.stats.json")
        for s in ("train", "valid", "test")
    }

    software_versions = {}
    for pkg in [
        "torch",
        "transformers",
        "numpy",
        "pandas",
        "pyarrow",
        "rdkit",
        "guacamol",
        "fcd",
        "safe-mol",
    ]:
        try:
            software_versions[pkg] = _im.version(pkg)
        except _im.PackageNotFoundError:
            software_versions[pkg] = "unknown"

    return {
        "raw_file_hashes": {s: raw_verif[s]["sha256"] for s in ("train", "valid", "test")},
        "raw_file_md5": {s: raw_verif[s]["md5"] for s in ("train", "valid", "test")},
        "splits_audit_sha256": splits_audit_hash,
        "splits_audit_disjointness_verified": splits_audit["disjointness_check"][
            "verified_pairwise_disjoint"
        ],
        "safe_parquet_sha256": {
            s: safe_stats[s]["output_sha256"] for s in ("train", "valid", "test")
        },
        "tokenizer_name": TOKENIZER_NAME,
        "tokenizer_revision": TOKENIZER_REVISION,
        "software_versions_at_manifest_generation": software_versions,
    }, safe_stats


SHARED_BASE = {
    "TOKENIZER_NAME": TOKENIZER_NAME,
    "TOKENIZER_REVISION": TOKENIZER_REVISION,
    "D_MODEL": 768,
    "ENCODER_LAYERS": 6,
    "DECODER_LAYERS": 6,
    "ENCODER_ATTENTION_HEADS": 12,
    "DECODER_ATTENTION_HEADS": 12,
    "ENCODER_FFN_DIM": 3072,
    "DECODER_FFN_DIM": 3072,
    "MAX_POSITION_EMBEDDINGS": 202,
    "ACTIVATION_FUNCTION": "gelu",
    "DROPOUT": 0.1,
    "ATTENTION_DROPOUT": 0.1,
    "ACTIVATION_DROPOUT": 0.1,
    "SCALE_EMBEDDING": True,
    "MAX_LEN": 200,
    "N_ROWS": 0,
    "TRAIN_BATCH_SIZE": 64,
    "VALID_BATCH_SIZE": 64,
    "TRAIN_EPOCHS": 15,
    "LEARNING_RATE": 2.0e-4,
    "WEIGHT_DECAY": 0.01,
    "GRADIENT_ACCUMULATION_STEPS": 1,
    "WARMUP_STEPS": 2000,
    "FP16": False,
    "BF16": True,
    "EVAL_STEPS": 1000,
    "LOGGING_STEPS": 100,
    "SAVE_TOTAL_LIMIT": 3,
    "LOAD_BEST_MODEL_AT_END": True,
    "EARLY_STOPPING_PATIENCE": 5,
    "EARLY_STOPPING_THRESHOLD": 1.0e-5,
    "DATALOADER_NUM_WORKERS": 0,
    "PREDICTION_LOSS_ONLY": False,
    "DISABLE_EARLY_STOPPING": True,
    "EVAL_SAVE_STRATEGY": "epoch",
    "MASKING_SCHEME": ARM,
    "WANDB_PROJECT": "fm-fragment-ablation",
}


def run_id_for(condition_label, train_seed):
    return f"{ARM}__{condition_label}__seed{train_seed}"


def build_config(shared, condition_label, mask_fraction, p_full, train_seed):
    run_id = run_id_for(condition_label, train_seed)
    run_dir = RUN_OUT_ROOT / run_id
    cfg = dict(shared)
    cfg["MASK_FRACTION"] = mask_fraction
    cfg["P_FULL"] = p_full
    cfg["SEED"] = train_seed
    cfg["EVAL_SEED"] = EVAL_SEED
    cfg["OUTPUT_DIR"] = str(run_dir / "output")
    cfg["OUTPUT_DIR_BEST"] = str(run_dir / "final-checkpoint")
    cfg["WANDB_RUN_NAME"] = run_id
    return run_id, run_dir, cfg


def main():
    parser = argparse.ArgumentParser(description="FM training config + manifest generator")
    parser.add_argument("--expected_n_runs", type=int, default=75)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--acknowledge_pfull_zero_collapse",
        action="store_true",
        help="Required to proceed if 4_audit_fragment_budgets.py found any "
        "single-fragment/zero-fragment training molecule (i.e. p_full=0 is not "
        "a true zero-full-mask-exposure control). Pass this only after reviewing "
        "data/safe/fragment_budget_audit.json and deciding this is acceptable.",
    )
    args = parser.parse_args()

    check_prerequisites(acknowledge_pfull_zero_collapse=args.acknowledge_pfull_zero_collapse)
    provenance, safe_stats = gather_provenance()

    shared = dict(SHARED_BASE)
    shared["DATA_TRAIN_PARQUET"] = safe_stats["train"]["output_path"]
    shared["DATA_VALID_PARQUET"] = safe_stats["valid"]["output_path"]
    shared["DATA_TRAIN_PARQUET_SHA256"] = safe_stats["train"]["output_sha256"]
    shared["DATA_VALID_PARQUET_SHA256"] = safe_stats["valid"]["output_sha256"]
    # Record test provenance without exposing test data to model selection.
    test_parquet_path = safe_stats["test"]["output_path"]
    test_parquet_sha256 = safe_stats["test"]["output_sha256"]

    labels = [label for label, _, _ in CONDITIONS]
    assert len(labels) == len(set(labels)), f"duplicate condition labels: {labels}"
    assert len(CONDITIONS) == len(P_FULL_VALUES) * len(MASK_FRACTION_VALUES)

    runs = []
    for condition_label, mask_fraction, p_full in CONDITIONS:
        for train_seed in TRAIN_SEEDS:
            run_id, run_dir, cfg = build_config(
                shared, condition_label, mask_fraction, p_full, train_seed
            )
            runs.append((run_id, run_dir, cfg, condition_label, mask_fraction, p_full, train_seed))

    run_ids = [r[0] for r in runs]
    assert len(run_ids) == len(
        set(run_ids)
    ), f"duplicate run_id(s): {[r for r in run_ids if run_ids.count(r) > 1]}"
    output_dirs = [r[2]["OUTPUT_DIR"] for r in runs]
    assert len(output_dirs) == len(set(output_dirs)), "duplicate OUTPUT_DIR(s)"
    wandb_names = [r[2]["WANDB_RUN_NAME"] for r in runs]
    assert len(wandb_names) == len(set(wandb_names)), "duplicate WANDB_RUN_NAME(s)"

    expected_from_matrix = len(CONDITIONS) * len(TRAIN_SEEDS)
    assert (
        len(runs) == expected_from_matrix
    ), f"internal inconsistency: generated {len(runs)} but matrix implies {expected_from_matrix}"
    assert len(runs) == args.expected_n_runs, (
        f"generated {len(runs)} runs but --expected_n_runs={args.expected_n_runs} -- "
        f"fix one or the other before proceeding."
    )

    print(
        f"[Validated] {len(runs)} unique runs "
        f"({len(CONDITIONS)} conditions x {len(TRAIN_SEEDS)} train seeds, Fragment arm only)"
    )
    print(f"[Provenance] train parquet sha256: {shared['DATA_TRAIN_PARQUET_SHA256'][:16]}...")
    print(f"[Provenance] valid parquet sha256: {shared['DATA_VALID_PARQUET_SHA256'][:16]}...")
    print(
        f"[Provenance] test  parquet sha256: {test_parquet_sha256[:16]}... (recorded, NOT used in training config)"
    )
    print(f"[Provenance] tokenizer revision pinned: {TOKENIZER_REVISION}")

    if args.dry_run:
        for run_id, run_dir, cfg, condition_label, mask_fraction, p_full, train_seed in runs:
            print(f"  {run_id}  p_full={p_full}  mask_fraction={mask_fraction}  seed={train_seed}")
        print("[Dry run] no files written.")
        return

    CONFIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_OUT_ROOT.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for run_id, run_dir, cfg, condition_label, mask_fraction, p_full, train_seed in runs:
        config_path = CONFIG_OUT_DIR / f"{run_id}.yaml"
        header = (
            f"# AUTO-GENERATED by 5_generate_configs.py -- DO NOT HAND-EDIT.\n"
            f"# run_id={run_id}  condition={condition_label}  arm={ARM}\n"
            f"# mask_fraction={mask_fraction}  p_full={p_full}  train_seed={train_seed}\n\n"
        )
        with open(config_path, "w") as f:
            f.write(header)
            yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

        config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]

        manifest_rows.append(
            {
                "run_id": run_id,
                "condition_label": condition_label,
                "arm": ARM,
                "mask_fraction": mask_fraction,
                "p_full": p_full,
                "train_seed": train_seed,
                "config_path": str(config_path),
                "config_hash": config_hash,
                "output_dir": cfg["OUTPUT_DIR"],
                "output_dir_best": cfg["OUTPUT_DIR_BEST"],
                "wandb_run_name": cfg["WANDB_RUN_NAME"],
                "gen_seeds": GEN_SEEDS,
                "fcd_reference_seed": FCD_REFERENCE_SEED,
                "n_generate_attempts": N_GENERATE_ATTEMPTS,
                "n_valid_for_fcd": N_VALID_FOR_FCD,
                "training_state": "pending",
                "selected_checkpoint_global_step": None,
                "selected_checkpoint_epoch_equiv": None,
                "selected_checkpoint_eval_loss": None,
                "selected_checkpoint_path": None,
                "generation_state": "pending",
                "generation_replicate_summary_path": None,
            }
        )

    fragment_budget_audit = _load_json(SAFE_DIR / "fragment_budget_audit.json")
    structural = fragment_budget_audit.get("pfull_zero_structural_collapse_check", {})
    provenance["pfull_zero_structural_collapse_check"] = structural
    provenance["pfull_zero_structural_collapse_acknowledged"] = args.acknowledge_pfull_zero_collapse

    manifest = {
        "data_provenance": provenance,
        "test_parquet_path": test_parquet_path,
        "test_parquet_sha256": test_parquet_sha256,
        "n_conditions": len(CONDITIONS),
        "n_train_seeds": len(TRAIN_SEEDS),
        "n_total_runs": len(manifest_rows),
        "runs": manifest_rows,
    }

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[Saved] {len(manifest_rows)} configs -> {CONFIG_OUT_DIR}")
    print(f"[Saved] manifest -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
