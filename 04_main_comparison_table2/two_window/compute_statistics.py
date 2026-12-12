"""Welch ANOVA and Games-Howell tests for the main comparison."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
DEFAULT_PER_SEED = HERE.parent / "results" / "table2_panel_a_per_seed.csv"
DEFAULT_CONDITION = "temperature_1.0_top_p_1.0_top_k_50_max_length_202_batch_256"
DEFAULT_FRAGBART = "FragBART (0.60,0.75)"
OUTCOMES = [
    ("genuine_yield_per_10k", "Genuine yield per 10,000"),
    ("novelty", "Novelty (wrt train)"),
    ("raw_fcd_test", "Raw FCD (wrt test)"),
]
NATIVE = "shared_native_streams"


def condition_frame(df, condition):
    matched = df[df["condition_id"] == condition]
    native = df[df["condition_id"] == NATIVE]
    return pd.concat([matched, native], ignore_index=True)


def paired_checkpoints(frame, a, b):
    rows = []
    left = frame[frame["model"] == a].set_index("generation_seed")
    right = frame[frame["model"] == b].set_index("generation_seed")
    seeds = sorted(set(left.index) & set(right.index))
    for column in [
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
    ]:
        x = left.loc[seeds, column].to_numpy(float)
        y = right.loc[seeds, column].to_numpy(float)
        t, p = stats.ttest_rel(x, y)
        rows.append(
            {
                "metric": column,
                "mean_a": x.mean(),
                "mean_b": y.mean(),
                "mean_difference": (x - y).mean(),
                "sd_of_difference": (x - y).std(ddof=1),
                "paired_t": t,
                "p_value": p,
                "n_seeds": len(seeds),
            }
        )
    return pd.DataFrame(rows)


def welch_anova(groups):
    k = len(groups)
    n = np.array([len(g) for g in groups], float)
    mean = np.array([g.mean() for g in groups])
    var = np.array([g.var(ddof=1) for g in groups])
    w = n / var
    grand = (w * mean).sum() / w.sum()
    numerator = ((w * (mean - grand) ** 2).sum()) / (k - 1)
    lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    denominator = 1 + 2 * (k - 2) / (k**2 - 1) * lam
    f = numerator / denominator
    df2 = (k**2 - 1) / (3 * lam)
    return f, k - 1, df2, stats.f.sf(f, k - 1, df2)


def games_howell(frame, column, models):
    rows = []
    data = {m: frame[frame["model"] == m][column].to_numpy(float) for m in models}
    k = len(models)
    for a, b in itertools.combinations(models, 2):
        x, y = data[a], data[b]
        na, nb = len(x), len(y)
        va, vb = x.var(ddof=1), y.var(ddof=1)
        se = np.sqrt(va / na + vb / nb)
        difference = x.mean() - y.mean()
        df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        t = difference / se
        p = stats.studentized_range.sf(abs(t) * np.sqrt(2), k, df)
        half = stats.t.ppf(0.975, df) * se
        rows.append(
            {
                "outcome": column,
                "model_a": a,
                "model_b": b,
                "difference": difference,
                "ci_low": difference - half,
                "ci_high": difference + half,
                "t": t,
                "df": df,
                "p_adj": min(p, 1.0),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-seed", type=Path, default=DEFAULT_PER_SEED)
    parser.add_argument("--condition", default=DEFAULT_CONDITION)
    parser.add_argument("--fragbart", default=DEFAULT_FRAGBART)
    parser.add_argument("--output-dir", type=Path, default=HERE.parent / "results")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.per_seed)
    frame = condition_frame(df, args.condition)

    other = (
        "FragBART (0.60,0.60)"
        if args.fragbart == "FragBART (0.60,0.75)"
        else "FragBART (0.60,0.75)"
    )
    paired = None
    if other in set(frame["model"]):
        paired = paired_checkpoints(frame, args.fragbart, other)
        paired.to_csv(out / "checkpoint_paired_comparison.csv", index=False)

    models = [
        args.fragbart,
        "SAFE-GPT",
        "GenMol",
        "SELF-BART reconstruction",
        "VAE",
        "AAE",
        "MolGPT",
        "SMILES-LSTM",
    ]
    welch, pairwise = [], []
    for column, label in OUTCOMES:
        groups = [frame[frame["model"] == m][column].to_numpy(float) for m in models]
        for m, g in zip(models, groups):
            if len(g) != 5:
                raise SystemExit(f"{m}/{column} has {len(g)} seeds, expected 5")
        f, df1, df2, p = welch_anova(groups)
        welch.append({"outcome": label, "F": f, "df1": df1, "df2": df2, "p": p})
        pairwise.extend(games_howell(frame, column, models))
    pd.DataFrame(welch).to_csv(out / "welch_anova.csv", index=False)
    pd.DataFrame(pairwise).to_csv(out / "games_howell.csv", index=False)
    (out / "stats_manifest.json").write_text(
        json.dumps(
            {
                "condition": args.condition,
                "fragbart_configuration": args.fragbart,
                "models": models,
                "per_seed_source": (
                    "results/table2_panel_a_per_seed.csv"
                    if args.per_seed.resolve() == DEFAULT_PER_SEED.resolve()
                    else str(args.per_seed)
                ),
                "generation_seeds": sorted(int(s) for s in frame["generation_seed"].unique()),
                "paired_checkpoint_comparison": paired is not None,
            },
            indent=2,
        )
        + "\n"
    )
    print(pd.DataFrame(welch).to_string(index=False))
    if paired is not None:
        print()
        print(paired.to_string(index=False))


if __name__ == "__main__":
    raise SystemExit(main())
