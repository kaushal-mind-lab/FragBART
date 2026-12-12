"""Chance baseline for withheld-fragment recovery.

Each case keeps its own masked fragments and is scored against the decoded
largest component of a different case at the same masking level. The reported
value is the mean over those re-pairings. Scoring otherwise matches
score_masked_fragments.py.
"""

import sys
from pathlib import Path

sys.path = [path for path in sys.path if ".local" not in path]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json

import numpy as np

from score_masked_fragments import masked_fragments, score_case


def derangement(n_cases, rng):
    """Permute cases so none is paired with its own decoded molecule."""
    order = rng.permutation(n_cases)
    # A plain shuffle can leave a case paired with itself. Repair those spots.
    fixed = np.flatnonzero(order == np.arange(n_cases))
    if fixed.size == 1:
        index = int(fixed[0])
        other = (index + 1) % n_cases
        order[index], order[other] = order[other], order[index]
    elif fixed.size > 1:
        order[fixed] = np.roll(order[fixed], 1)
    if np.any(order == np.arange(n_cases)):
        raise RuntimeError("permutation still pairs a case with its own decode")
    return order


def score_level(cases, repeats, seed):
    """Mean recovery and fragment Tanimoto over re-pairings of one masking level."""
    rng = np.random.default_rng(seed)
    cache = {"keys": {}, "fps": {}, "fragment_keys": {}, "fragment_mols": {}, "query_fps": {}}
    recoveries = []
    tanimotos = []
    n_cases = len(cases)
    for _ in range(repeats):
        order = derangement(n_cases, rng)
        case_recovery = []
        fragment_tanimoto = []
        for query_index, donor_index in enumerate(order):
            donor = cases[int(donor_index)]
            paired = dict(cases[query_index])
            # Withheld fragments stay with this case. Only the decoded molecule changes.
            paired["lcc_valid"] = donor.get("lcc_valid")
            paired["generated_lcc_smiles"] = donor.get("generated_lcc_smiles")
            scored = score_case(paired, cache)
            case_recovery.append(scored["recovery"])
            fragment_tanimoto.extend(scored["fragment_tanimotos"])
        recoveries.append(float(np.mean(case_recovery)))
        tanimotos.append(float(np.mean(fragment_tanimoto)))
    n_masked = [
        len(masked_fragments(case["original_safe"], case["corrupted_encoder"])) for case in cases
    ]
    return {
        "n_cases": n_cases,
        "repeats": repeats,
        "seed": seed,
        "mean_masked_fragments_per_case": float(np.mean(n_masked)),
        "baseline_recovery_mean": float(np.mean(recoveries)),
        "baseline_recovery_sd": float(np.std(recoveries, ddof=1)),
        "baseline_recovery_min": float(np.min(recoveries)),
        "baseline_recovery_max": float(np.max(recoveries)),
        "baseline_fragment_tanimoto_mean": float(np.mean(tanimotos)),
        "baseline_fragment_tanimoto_sd": float(np.std(tanimotos, ddof=1)),
        "recovery_by_repeat": recoveries,
        "fragment_tanimoto_by_repeat": tanimotos,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-case", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.per_case.read_text().splitlines() if line.strip()]
    grouped = {}
    for record in records:
        grouped.setdefault(float(record["mask_fraction"]), []).append(record)
    rows = []
    for mask_fraction in sorted(grouped):
        cases = grouped[mask_fraction]
        if len(cases) != 500:
            raise ValueError(f"mask_fraction {mask_fraction} has {len(cases)} cases, expected 500")
        summary = score_level(cases, args.repeats, args.seed)
        summary["mask_fraction"] = mask_fraction
        rows.append(summary)
        print(
            f"mask_fraction={mask_fraction:.2f}  "
            f"baseline_recovery={summary['baseline_recovery_mean']:.6f}  "
            f"sd={summary['baseline_recovery_sd']:.6f}  "
            f"fragment_tanimoto={summary['baseline_fragment_tanimoto_mean']:.6f}  "
            f"mean_masked={summary['mean_masked_fragments_per_case']:.4f}",
            flush=True,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "mask_fraction",
        "n_cases",
        "repeats",
        "seed",
        "mean_masked_fragments_per_case",
        "baseline_recovery_mean",
        "baseline_recovery_sd",
        "baseline_fragment_tanimoto_mean",
        "baseline_fragment_tanimoto_sd",
    ]
    csv_lines = [",".join(columns)]
    for row in rows:
        csv_lines.append(",".join(str(row[column]) for column in columns))
    csv_path = args.output_dir / "table3_fragment_recovery_baseline.csv"
    csv_path.write_text("\n".join(csv_lines) + "\n")
    path = args.output_dir / "table3_fragment_recovery_baseline.json"
    path.write_text(
        json.dumps(
            {
                "pairing": "derangement of decoded largest components within each masking level",
                "repeats": args.repeats,
                "seed": args.seed,
                "levels": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"wrote {csv_path}")
    print(f"wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
