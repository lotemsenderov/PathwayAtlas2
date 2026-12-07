"""Plot CAMEL gene effects and significance counts by MSK type."""

import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gene_level.delta_means_violins.plot_msk_delta_means import (
    CANCER_GENE_ROLES,
    DUAL_ROLE,
    NEITHER,
    OUTSIDE_MSK,
    OUTSIDE_MSK_COLOR,
    classify_msk_genes,
    gene_type_memberships,
    gene_type_palette,
)
from pathway_level.consensus.matched_scatter_plot import save_scatter
from definitions import GENE_LEVEL

DEFAULT_RESULTS = PROJECT_ROOT / "results" / "gene_level_results" / "pan_cancer_gene_distances.csv"
SIGNIFICANCE_THRESHOLDS = (0.5, 0.1, 0.05, 0.01, 0.001, 0.0005)
DELTA_MEANS_EDGES = (-np.inf, -0.20, -0.10, 0, 0.10, 0.20, 0.30, 0.40, np.inf)


def _plot_gene_counts(group_counts, colors, labels, output_path, *, xlabel, title, figsize=(9.6, 4.8)):
    groups = tuple(colors)
    positions = np.arange(len(labels))
    width = 0.24
    largest_count = 0
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")

    offsets = (np.arange(len(groups)) - (len(groups) - 1) / 2) * width
    for group, offset in zip(groups, offsets):
        tested, counts = group_counts[group]
        bars = ax.bar(positions + offset, counts, width, color=colors[group],
                      label=f"{group} (n={tested:,} tested)")
        ax.bar_label(bars, labels=[f"{value:,}" for value in counts], padding=3, fontsize=9)
        largest_count = max(largest_count, *counts)

    ax.set_xticks(positions, labels)
    ax.set(xlabel=xlabel, ylabel="Number of significant genes",
           ylim=(0, max(1, largest_count * 1.16)))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="0.9")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=len(groups), frameon=False, fontsize=9)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_significance_counts(
    values, memberships, output_path, *, metric, symbol, colors=None,
    thresholds=SIGNIFICANCE_THRESHOLDS,
):
    if colors is None:
        colors = gene_type_palette((*CANCER_GENE_ROLES, OUTSIDE_MSK))
    valid = values.between(0, 1)
    group_counts = {}
    for group in colors:
        members = values[valid & memberships[group]] if group in memberships else values.iloc[:0]
        counts = [int(members.lt(threshold).sum()) for threshold in thresholds]
        group_counts[group] = (len(members), counts)
        print(f"{metric} {group} counts (n={len(members):,} tested): {counts}")

    _plot_gene_counts(
        group_counts, colors, [f"{threshold:g}" for threshold in thresholds], output_path,
        xlabel=f"{metric} threshold ({symbol} < cutoff)",
        title=f"Significant genes by {metric} threshold",
    )


def plot_delta_means_counts(
    delta_means, values, memberships, output_path, *, metric, symbol, cutoff, colors=None,
):
    if colors is None:
        colors = gene_type_palette((*CANCER_GENE_ROLES, OUTSIDE_MSK))
    valid = np.isfinite(delta_means) & values.between(0, 1)
    bins = pd.cut(delta_means, DELTA_MEANS_EDGES, right=False)
    significant = values.lt(cutoff)
    group_counts = {}
    for group in colors:
        member_mask = valid & memberships.get(group, False)
        counts = bins[member_mask & significant].value_counts(sort=False)
        group_counts[group] = (int(member_mask.sum()), counts.to_list())

    cut_points = DELTA_MEANS_EDGES[1:-1]
    labels = [
        f"< {cut_points[0]:g}",
        *(f"[{left:g}, {right:g})" for left, right in zip(cut_points, cut_points[1:])),
        f"≥ {cut_points[-1]:g}",
    ]
    _plot_gene_counts(
        group_counts, colors, labels, output_path,
        xlabel="Delta means", title=f"Significant genes by delta means ({metric}, {symbol} < {cutoff:g})",
        figsize=(11.2, 4.8),
    )


def plot_volcano(results, output_stem, cutoff):
    gene_types = results["msk_type"]
    memberships = gene_type_memberships(gene_types)
    palette = gene_type_palette(memberships)
    matched = gene_types.ne(OUTSIDE_MSK)
    dual_role = gene_types.eq(DUAL_ROLE)
    highlights = [
        (f"{group} (n={mask.sum():,})", palette[group], mask & ~dual_role, "o")
        for group, mask in memberships.items()
        if group != OUTSIDE_MSK
    ]
    if dual_role.any():
        for role, half in zip(CANCER_GENE_ROLES, ("left", "right")):
            highlights.append((None, palette[role], dual_role, MarkerStyle("o", fillstyle=half)))

    # Match the consensus plot's convention for display of an exact zero q-value.
    significance = -np.log10(results["q_value"].clip(lower=1e-300))
    save_scatter(
        results["delta_means"],
        significance,
        pd.Series(np.nan, index=results.index, dtype=float),
        matched,
        names=results["gene_name"].fillna(results["gene_id"]),
        output_stem=output_stem,
        background_label=f"Other tested genes (n={(~matched).sum():,})",
        highlight_groups=highlights,
        cutoff=cutoff,
        background_color=OUTSIDE_MSK_COLOR,
        background_size=8,
        background_alpha=0.28,
        highlight_size=32,
    )
    print(f"Plotted {len(results):,} genes, including {matched.sum():,} MSK-listed genes.")
    print(f"Saved {output_stem}.png and {output_stem}.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS,
                        help="CAMEL gene results CSV (default: pan-cancer).")
    parser.add_argument("--output-dir", type=Path, default=HERE,
                        help="Directory for the volcano and significance count plots.")
    parser.add_argument("--cutoff", type=float, default=0.05,
                        help="Significance cutoff for the volcano FDR line and delta-means counts (default: 0.05).")
    args = parser.parse_args()
    if not 0 < args.cutoff < 1:
        parser.error("--cutoff must be between 0 and 1.")

    results = pd.read_csv(args.results)
    valid = results["q_value"].between(0, 1)
    if "p_value" in results:
        valid |= results["p_value"].between(0, 1)
    results = results.loc[valid].copy()
    try:
        results["msk_type"] = classify_msk_genes(results["gene_id"])
    except ValueError as error:
        parser.error(f"{args.results}: {error}")
    results = results.loc[results["msk_type"].ne(NEITHER)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort = args.results.stem.removesuffix("_gene_distances")
    memberships = gene_type_memberships(results["msk_type"])
    for column, metric, symbol, filename in (
        ("q_value", "FDR", "q", "msk_significance_counts.png"),
        ("p_value", "Raw p-value", "p", "msk_p_value_significance_counts.png"),
    ):
        if column in results:
            signifcance_counts_path = f"{GENE_LEVEL}/significance_counts/{cohort}_{filename}"
            plot_significance_counts(results[column], memberships, signifcance_counts_path, metric=metric, symbol=symbol)
            print(f"Saved {signifcance_counts_path}")
            delta_path = f"{GENE_LEVEL}/delta_means_counts/{cohort}_{filename}"
            plot_delta_means_counts(
                results["delta_means"], results[column], memberships, delta_path,
                metric=metric, symbol=symbol, cutoff=args.cutoff,
            )
            print(f"Saved {delta_path}")

    volcano = results.loc[np.isfinite(results["delta_means"]) & results["q_value"].between(0, 1)]
    if volcano.empty:
        parser.error(f"No genes in the displayed groups with finite delta means and valid q-values in {args.results}.")
    plot_volcano(volcano, args.output_dir / f"{cohort}_msk_delta_means_volcano", args.cutoff)


if __name__ == "__main__":
    main()
