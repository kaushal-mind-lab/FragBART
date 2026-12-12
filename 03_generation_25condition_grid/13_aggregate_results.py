"""Aggregate the verified sweep hierarchically and render S1-style outputs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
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
    "raw_fcd_validation",
]


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fmt(mean, sd, metric):
    if metric == "validity":
        return f"${mean:.4f}\\pm{sd:.4f}$"
    if metric == "novelty":
        return f"${mean:.3f}\\pm{sd:.3f}$"
    if metric == "raw_fcd_validation":
        mean_text = f"{mean:.1f}" if mean >= 10 else f"{mean:.3f}"
        return f"${mean_text}\\pm{sd:.3g}$"
    raise ValueError(metric)


def write_s1(condition_summary, selected, output):
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\caption{\textbf{Generation metrics across all 25 corruption settings under the "
        r"two-window validation-selection protocol.} Each checkpoint and generation seed "
        r"produces at least 20,000 ordered raw attempts. Validity and novelty use the first "
        r"10,000 attempts after largest-component selection before validity checking; raw "
        r"validation FCD uses the first 10,000 valid molecules from the same stream, retaining "
        r"duplicates and applying no novelty filter, against the fixed 10,000-molecule "
        r"validation reference draw (seed 42). FragBART sampling uses temperature 1.0, "
        r"top-$p=1.0$, top-$k=50$, total sequence length 202 and batch size 256. Values are "
        r"mean $\pm$ sample standard deviation across training seeds 42--44; each checkpoint "
        r"first averages generation seeds 42--44. The bold row is the condition selected by "
        r"the lowest unrounded mean validation FCD.}",
        r"\label{tab:grid-new}",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{lllll}",
        r"\toprule",
        r"$p_{\mathrm{full}}$ & \texttt{mask\_fraction} & Validity & Novelty & Raw validation FCD \\",
        r"\midrule",
    ]
    for _, row in condition_summary.iterrows():
        cells = [
            f"{row.p_full:.2f}",
            f"{row.mask_fraction:.2f}",
            fmt(row.validity_mean, row.validity_sample_sd, "validity"),
            fmt(row.novelty_mean, row.novelty_sample_sd, "novelty"),
            fmt(
                row.raw_fcd_validation_mean, row.raw_fcd_validation_sample_sd, "raw_fcd_validation"
            ),
        ]
        line = " & ".join(cells) + r" \\"
        if row.condition_label == selected:
            line = r"\textbf{" + r"} & \textbf{".join(cells) + r"} \\"
        lines.append(line)
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    output.write_text("\n".join(lines) + "\n")


def render_figure(summary, selected, output):
    p_values = sorted(summary.p_full.unique())
    m_values = sorted(summary.mask_fraction.unique())
    fcd = summary.pivot(
        index="p_full", columns="mask_fraction", values="raw_fcd_validation_mean"
    ).loc[p_values, m_values]
    novelty = summary.pivot(index="p_full", columns="mask_fraction", values="novelty_mean").loc[
        p_values, m_values
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)
    image = axes[0].imshow(
        fcd.values,
        origin="lower",
        aspect="auto",
        norm=LogNorm(vmin=fcd.values.min(), vmax=fcd.values.max()),
        cmap="viridis",
    )
    fig.colorbar(image, ax=axes[0], label="Raw validation FCD (log scale)")
    image2 = axes[1].imshow(
        novelty.values,
        origin="lower",
        aspect="auto",
        vmin=novelty.values.min(),
        vmax=novelty.values.max(),
        cmap="magma",
    )
    fig.colorbar(image2, ax=axes[1], label="Novelty")
    for axis, title in zip(axes[:2], ["Distributional fidelity", "Novelty vs training set"]):
        axis.set_title(title)
        axis.set_xticks(range(len(m_values)), [f"{v:.2f}" for v in m_values])
        axis.set_yticks(range(len(p_values)), [f"{v:.2f}" for v in p_values])
        axis.set_xlabel("mask_fraction")
        axis.set_ylabel("p_full")
    selected_row = summary[summary.condition_label.eq(selected)].iloc[0]
    sx, sy = m_values.index(selected_row.mask_fraction), p_values.index(selected_row.p_full)
    for axis in axes[:2]:
        axis.scatter(
            [sx], [sy], marker="*", s=190, facecolors="none", edgecolors="white", linewidths=1.8
        )
    frontier = summary[summary.p_full.gt(0)].sort_values("novelty_mean")
    axes[2].scatter(
        frontier.novelty_mean,
        frontier.raw_fcd_validation_mean,
        c=frontier.p_full,
        cmap="plasma",
        s=48,
        edgecolors="black",
        linewidths=0.35,
    )
    axes[2].scatter(
        [selected_row.novelty_mean],
        [selected_row.raw_fcd_validation_mean],
        marker="*",
        s=210,
        facecolors="none",
        edgecolors="black",
        linewidths=1.8,
    )
    axes[2].set_xlabel("Novelty vs training set")
    axes[2].set_ylabel("Raw validation FCD")
    axes[2].set_title("Validation fidelity–novelty trade-off")
    axes[2].grid(alpha=0.2)
    fig.suptitle("FragBART corruption sweep", fontsize=13)
    fig.savefig(output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    registry = json.loads((HERE / "experiment_registry.json").read_text())
    rows = []
    for entry in registry["entries"]:
        metric_path = Path(entry["metrics_path"])
        genuine_path = Path(entry["genuine_path"])
        if not metric_path.exists() or not genuine_path.exists():
            raise FileNotFoundError(f"Incomplete scoring for {entry['entry_id']}")
        metric = json.loads(metric_path.read_text())
        genuine = json.loads(genuine_path.read_text())
        if not metric.get("complete") or not genuine.get("complete"):
            raise ValueError(f"Incomplete result for {entry['entry_id']}")
        row = {**metric}
        row.update(
            {
                "genuine_yield_per_10k": genuine["genuine_yield_per_10k"],
                "near_duplicate_novel_count_per_10k": genuine["near_duplicate_novel_count_per_10k"],
            }
        )
        rows.append(row)
    per_stream = pd.DataFrame(rows).sort_values(
        ["p_full", "mask_fraction", "training_seed", "generation_seed"]
    )
    if len(per_stream) != 225:
        raise ValueError("Expected 225 stream rows")
    if not per_stream["cascade_accounting_pass"].all():
        raise ValueError("A cascade accounting check failed")
    if not per_stream["n_distribution_valid"].eq(10_000).all():
        raise ValueError("A distribution window is incomplete")

    checkpoint = per_stream.groupby(
        ["condition_label", "p_full", "mask_fraction", "training_seed"], as_index=False
    )[METRICS].mean()
    if len(checkpoint) != 75:
        raise ValueError("Expected 75 checkpoint means")
    grouped = checkpoint.groupby(["condition_label", "p_full", "mask_fraction"], as_index=False)
    means = grouped[METRICS].mean().rename(columns={metric: f"{metric}_mean" for metric in METRICS})
    sds = (
        grouped[METRICS]
        .std(ddof=1)
        .rename(columns={metric: f"{metric}_sample_sd" for metric in METRICS})
    )
    condition = means.merge(sds, on=["condition_label", "p_full", "mask_fraction"]).sort_values(
        ["p_full", "mask_fraction"]
    )
    selected_row = condition.loc[condition.raw_fcd_validation_mean.idxmin()]
    selected = selected_row.condition_label
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    per_stream.to_csv(results / "all_225_per_stream.csv", index=False)
    checkpoint.to_csv(results / "all_75_checkpoint_means.csv", index=False)
    condition.to_csv(results / "all_25_condition_summary.csv", index=False)
    atomic_json(
        results / "selection.json",
        {
            "selection_reference": "validation",
            "selection_metric": "lowest unrounded hierarchical mean raw FCD",
            "selected_condition": selected,
            "p_full": selected_row.p_full,
            "mask_fraction": selected_row.mask_fraction,
            "raw_fcd_validation_mean": selected_row.raw_fcd_validation_mean,
            "raw_fcd_validation_sample_sd": selected_row.raw_fcd_validation_sample_sd,
            "test_data_used_for_selection": False,
            "hierarchy": "generation seeds averaged within checkpoint, then training-seed means summarized",
        },
    )
    write_s1(condition, selected, results / "table_s1.tex")
    render_figure(condition, selected, results / "figure_sweep")
    print(
        json.dumps(
            {
                "selected_condition": selected,
                "p_full": selected_row.p_full,
                "mask_fraction": selected_row.mask_fraction,
                "raw_fcd_validation_mean": selected_row.raw_fcd_validation_mean,
                "raw_fcd_validation_sample_sd": selected_row.raw_fcd_validation_sample_sd,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
