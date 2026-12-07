"""Compare CAMEL gene effects for MutSig drivers and other tested genes."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = OUTPUT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gene_level.delta_means_violins.plot_msk_delta_means import (
    RESULTS_DIR,
    add_significance_brackets,
    annotate_extreme_genes,
    compare_gene_types,
    draw_violins,
)
from definitions import set_paper_palette
from gene_level.mutsig_gene_types import match_mutsig_drivers
import matplotlib.pyplot as plt

DRIVERS = "MutSig drivers"
OTHER_GENES = "Other tested genes"
PALETTE = {DRIVERS: "#4c78a8", OTHER_GENES: "#BBBBBB"}
Q_THRESHOLD = 0.025


def plot_threshold_panels(panels, output_path, *, horizontal):
    rows, columns = (2, 1) if horizontal else (1, 2)
    fig, axes = plt.subplots(rows, columns, figsize=(10.5, 8) if horizontal else (13, 6))
    fig.suptitle("CAMEL gene effects by MutSig driver status")
    effect_limits = []
    for ax, (title, genes, comparisons) in zip(axes, panels):
        ax.set_title(title)
        if genes.empty:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No genes passed this cutoff", transform=ax.transAxes,
                    ha="center", va="center")
            continue

        draw_violins(ax, genes, PALETTE, horizontal=horizontal)
        add_significance_brackets(ax, list(PALETTE), comparisons, horizontal=horizontal)
        effect_limits.append(ax.get_xlim() if horizontal else ax.get_ylim())

    low = min(lower for lower, _ in effect_limits)
    high = max(upper for _, upper in effect_limits)
    positions = {group: index for index, group in enumerate(PALETTE)}
    for ax, (_, genes, _) in zip(axes, panels):
        set_limits = ax.set_xlim if horizontal else ax.set_ylim
        set_limits(low, high)
        categories = genes["gene_type"].map(positions)
        annotate_extreme_genes(ax, genes, categories, PALETTE, horizontal=horizontal)

    fig.text(0.5, 0.015, "Two-sided Mann–Whitney U tests within panels.  * p < 0.05   ** p < 0.01",
             ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))
    fig.savefig(output_path, bbox_inches="tight", dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=RESULTS_DIR / "pan_cancer_gene_distances.csv",
        help="CAMEL gene-level results CSV (default: pan-cancer).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help="Directory for the two PNGs (default: beside this script).",
    )
    args = parser.parse_args()

    genes = pd.read_csv(args.results, usecols=["gene_id", "gene_name", "delta_means", "q_value"])
    genes = genes.loc[np.isfinite(genes["delta_means"])].copy()
    if genes.empty:
        parser.error(f"No genes with finite delta means in {args.results}.")

    matched = match_mutsig_drivers(genes["gene_name"])
    genes["gene_type"] = np.where(matched, DRIVERS, OTHER_GENES)
    panels = []
    significant = genes.loc[genes["q_value"].between(0, Q_THRESHOLD, inclusive="left")]
    for title, selected in (("All genes", genes), (f"CAMEL q < {Q_THRESHOLD:g}", significant)):
        comparisons = compare_gene_types(selected, PALETTE)
        panels.append((title, selected, comparisons))
        counts = selected["gene_type"].value_counts()
        print(title)
        for group in PALETTE:
            print(f"{group}: {counts.get(group, 0):,}")
        for left, right, _, _, raw, _ in comparisons:
            print(f"{left} vs {right}: p={raw:.4g}")

    set_paper_palette()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort = args.results.stem.removesuffix("_gene_distances")
    for suffix, horizontal in (("", True), ("_vertical", False)):
        output_path = args.output_dir / f"{cohort}_mutsig_delta_means_split_violin{suffix}.png"
        plot_threshold_panels(panels, output_path, horizontal=horizontal)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
