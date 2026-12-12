"""Audit realized fragment-mask budgets and p_full=0 edge cases."""

import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

import sys

sys.path = [
    p for p in sys.path if ".local" not in p
]  # Prevent user-site packages from shadowing the pinned environment.

import json
import time
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    build_tokenizer,
    tokenize_and_filter_by_length,
    _split_on_dot,
    _select_fragments_by_budget,
    _example_rng,
)

DATA_ROOT = Path(os.environ["FRAGBART_DATA_ROOT"])
FM_ROOT = DATA_ROOT / "FM"
TRAIN_PARQUET = FM_ROOT / "data" / "safe" / "guacamol_v1_train__safe_brics_noprefix.parquet"
OUTPUT_PATH = FM_ROOT / "data" / "safe" / "fragment_budget_audit.json"

MASK_FRACTIONS = [0.15, 0.30, 0.50, 0.60, 0.75]
MAX_LEN = 200
# Mirror the training RNG at epoch 0, including the leading p_full draw.
TRAIN_SEEDS = [42, 43, 44]
AUDIT_EPOCH = 0

# Fragment lengths depend on the tokenizer snapshot.
TOKENIZER_NAME = "datamol-io/safe-gpt"
TOKENIZER_REVISION = "3d5fa0988383e898d5ac5db7cd52bf715bc37061"


def time_elapsed(t0):
    s = int(time.time() - t0)
    return f"{s//3600:02d}h {(s%3600)//60:02d}m {s%60:02d}s"


def sha256_of_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_one_mask_fraction(kept_ids, dot_id, mask_fraction, train_seeds):
    """Pool realized budgets using the training collator's exact RNG state."""
    errors, achieved_frac = [], []
    for base_seed in train_seeds:
        for ids in kept_ids:
            body_ids = ids[1:-1]
            n = len(body_ids)
            if n == 0:
                continue
            rng = _example_rng(base_seed, ids, extra=AUDIT_EPOCH)
            rng.random()  # Align with the collator's p_full branch draw.
            target = max(1, round(mask_fraction * n))
            fragments = _split_on_dot(body_ids, dot_id)
            sel = _select_fragments_by_budget(fragments, target, rng)
            b_f = sum(len(fragments[i]) for i in sel)
            errors.append(b_f - target)
            achieved_frac.append(b_f / n)

    errors = np.array(errors)
    achieved_frac = np.array(achieved_frac)
    abs_errors = np.abs(errors)
    n_total = len(errors)
    return {
        "mask_fraction_nominal": mask_fraction,
        "n_rows_scored": n_total,
        "realized_mean_masked_fraction": float(achieved_frac.mean()),
        "realized_std_masked_fraction": float(achieved_frac.std()),
        "mae_from_nominal_tokens": float(abs_errors.mean()),
        "exact_match_pct": round(100.0 * (abs_errors == 0).sum() / n_total, 3),
        "median_abs_error_tokens": float(np.median(abs_errors)),
        "p95_abs_error_tokens": float(np.percentile(abs_errors, 95)),
    }


def audit_pfull_zero_structural_collapse(kept_ids, dot_id):
    """Count full-mask collapses separately from zero-content passthroughs.

    A single non-empty fragment becomes ``[BOS, MASK, EOS]``. An empty
    body or fragment remains ``[BOS, EOS]`` and receives no masking signal.
    """
    n_single_nonempty_fragment = 0
    n_degenerate_zero_content = 0
    for ids in kept_ids:
        body_ids = ids[1:-1]
        frags = _split_on_dot(body_ids, dot_id)
        if len(frags) == 0:
            n_degenerate_zero_content += 1
        elif len(frags) == 1:
            if len(frags[0]) >= 1:
                n_single_nonempty_fragment += 1
            else:
                n_degenerate_zero_content += 1
    return {
        "n_single_fragment_molecules": n_single_nonempty_fragment,
        "n_degenerate_zero_content_molecules": n_degenerate_zero_content,
        "structurally_capable_of_collapsing_to_bos_mask_eos": n_single_nonempty_fragment > 0,
        "structurally_capable_of_unmasked_passthrough": n_degenerate_zero_content > 0,
    }


def main():
    t0 = time.time()
    print("=" * 60)
    print("FM stage 4 -- realized Fragment-masking budget audit")
    print("=" * 60, flush=True)

    if not TRAIN_PARQUET.is_file():
        raise RuntimeError(f"{TRAIN_PARQUET} not found -- run 2_convert_to_safe.py first")

    train_parquet_sha256 = sha256_of_file(TRAIN_PARQUET)
    print(f"[audit] train parquet SHA256: {train_parquet_sha256[:16]}...", flush=True)

    tokenizer = build_tokenizer(TOKENIZER_NAME, revision=TOKENIZER_REVISION)
    dot_id = tokenizer.convert_tokens_to_ids(".")

    df = pd.read_parquet(TRAIN_PARQUET, columns=["safe"]).dropna()
    bodies = df["safe"].astype(str).tolist()
    print(
        f"[audit] loaded {len(bodies):,} training rows, tokenizing + length-filtering (no truncation)...",
        flush=True,
    )
    kept_ids, keep_mask = tokenize_and_filter_by_length(bodies, tokenizer, MAX_LEN)
    n_before, n_kept = len(bodies), len(kept_ids)
    print(
        f"[audit] kept {n_kept:,}/{n_before:,} rows ({100.0*(n_before-n_kept)/n_before:.2f}% dropped as too long)",
        flush=True,
    )

    results_by_mask = {}
    for mask_fraction in MASK_FRACTIONS:
        result = audit_one_mask_fraction(kept_ids, dot_id, mask_fraction, TRAIN_SEEDS)
        results_by_mask[str(mask_fraction)] = result
        print(
            f"  nominal={mask_fraction:.2f}  realized={result['realized_mean_masked_fraction']:.4f}"
            f"+/-{result['realized_std_masked_fraction']:.4f}  "
            f"MAE={result['mae_from_nominal_tokens']:.4f} tokens  "
            f"exact_match={result['exact_match_pct']:.2f}%",
            flush=True,
        )

    print("\n[audit] p_full=0 structural collapse check (entire training population)", flush=True)
    structural = audit_pfull_zero_structural_collapse(kept_ids, dot_id)
    print(
        f"  single-NON-EMPTY-fragment molecules (CAN collapse to [BOS,MASK,EOS]): "
        f"{structural['n_single_fragment_molecules']:,}"
    )
    print(
        f"  degenerate zero-content molecules (pass through UNMASKED as [BOS,EOS], "
        f"never [BOS,MASK,EOS]): {structural['n_degenerate_zero_content_molecules']:,}"
    )
    print(
        f"  structurally capable of [BOS,MASK,EOS] collapse via the arm-specific pathway: "
        f"{structural['structurally_capable_of_collapsing_to_bos_mask_eos']}"
    )
    print(
        f"  structurally capable of unmasked [BOS,EOS] passthrough (a DIFFERENT degenerate case): "
        f"{structural['structurally_capable_of_unmasked_passthrough']}"
    )

    out = {
        "train_parquet": str(TRAIN_PARQUET),
        "train_parquet_sha256": train_parquet_sha256,
        "max_len": MAX_LEN,
        "mask_fractions_audited": MASK_FRACTIONS,
        "n_rows_input": n_before,
        "n_rows_kept_after_length_filter": n_kept,
        "train_seeds_audited": TRAIN_SEEDS,
        "audit_epoch": AUDIT_EPOCH,
        "tokenizer_name": TOKENIZER_NAME,
        "tokenizer_revision": TOKENIZER_REVISION,
        "rng_construction": "_example_rng(base_seed, ids, extra=epoch) with the leading rng.random() "
        "p_full-branch draw consumed and discarded before fragment selection -- "
        "identical RNG construction AND identical RNG state to "
        "DataCollatorForFragmentMasking's actual training-time RNG at the point "
        "fragment selection begins, pooled across all 3 real training seeds at epoch 0",
        "by_mask_fraction": results_by_mask,
        "pfull_zero_structural_collapse_check": structural,
        "elapsed": time_elapsed(t0),
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[Saved] -> {OUTPUT_PATH}")
    print(f"[Done] {time_elapsed(t0)}")


if __name__ == "__main__":
    main()
