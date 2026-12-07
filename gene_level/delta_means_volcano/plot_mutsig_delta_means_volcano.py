"""Plot CAMEL gene effects and significance counts for MutSig drivers."""

import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gene_level.delta_means_volcano.plot_msk_delta_means_volcano import (
    SIGNIFICANCE_THRESHOLDS,
    plot_delta_means_counts,
    plot_significance_counts,
)
from gene_level.mutsig_gene_types import match_mutsig_drivers
from pathway_level.consensus.matched_scatter_plot import save_scatter

DEFAULT_RESULTS = PROJECT_ROOT / "results" / "gene_level_results" / "pan_cancer_gene_distances.csv"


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
    volcano = results.loc[np.isfinite(results["delta_means"]) & results["q_value"].between(0, 1)]
    if volcano.empty:
        parser.error(f"No genes with finite delta means and valid q-values in {args.results}.")

    matched_genes = match_mutsig_drivers(results["gene_name"])
    matched = matched_genes.loc[volcano.index]
    driver_count = matched.sum()
    significant_count = (matched & volcano["q_value"].lt(args.cutoff)).sum()
    nonsignificant_count = driver_count - significant_count
    driver_label = (
        f"MutSig drivers (n={driver_count:,})\n"
        f"CAMEL: {significant_count:,} significant, {nonsignificant_count:,} nonsignificant"
    )
    significance = -np.log10(volcano["q_value"].clip(lower=1e-300))
    cohort = args.results.stem.removesuffix("_gene_distances")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    driver_color = "#4c78a8"
    background_color = "#BBBBBB"
    memberships = {"MutSig drivers": matched_genes, "Other tested genes": ~matched_genes}
    colors = {"MutSig drivers": driver_color, "Other tested genes": background_color}
    thresholds = sorted((*SIGNIFICANCE_THRESHOLDS, 0.025, 0.024), reverse=True)
    for column, metric, symbol, filename in (
        ("q_value", "FDR", "q", "mutsig_significance_counts.png"),
        ("p_value", "Raw p-value", "p", "mutsig_p_value_significance_counts.png"),
    ):
        if column in results:
            count_path = args.output_dir / f"{cohort}_{filename}"
            plot_significance_counts(
                results[column], memberships, count_path, metric=metric, symbol=symbol,
                colors=colors, thresholds=thresholds,
            )
            print(f"Saved {count_path}")
            delta_path = count_path.with_name(f"{count_path.stem}_by_delta_means.png")
            plot_delta_means_counts(
                results["delta_means"], results[column], memberships, delta_path,
                metric=metric, symbol=symbol, cutoff=args.cutoff, colors=colors,
            )
            print(f"Saved {delta_path}")

    output_stem = args.output_dir / f"{cohort}_mutsig_delta_means_volcano"
    save_scatter(
        volcano["delta_means"],
        significance,
        pd.Series(np.nan, index=volcano.index, dtype=float),
        matched,
        names=volcano["gene_name"].fillna(volcano["gene_id"]),
        output_stem=output_stem,
        background_label=f"Other tested genes (n={(~matched).sum():,})",
        highlight_groups=[(driver_label, driver_color, matched, "o")],
        background_color=background_color,
        cutoff=args.cutoff,
        background_size=8,
        background_alpha=0.28,
        highlight_size=32,
        annotate_background_extremes=True,
    )
    print(f"Plotted {len(volcano):,} genes.\n{driver_label}")
    print(f"Saved {output_stem}.png and {output_stem}.pdf")


if __name__ == "__main__":
    main()
