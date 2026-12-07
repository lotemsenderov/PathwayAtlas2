"""Plot pan-cancer and BRCA CAMEL gene-level results against Bailey consensus drivers."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[3]))

from definitions import RESULTS_GENE_LEVEL_P
from PathwayAtlas2.pathway_level.consensus.matched_scatter_plot import (
    save_scatter,
)

THRESHOLD = 0.05


def plot_cohort(camel_cohort, bailey_cohort):
    results = pd.read_csv(Path(RESULTS_GENE_LEVEL_P) / f"{camel_cohort}_gene_distances.csv")
    results = results.dropna(subset=["delta_means", "p_value", "q_value"])
    gene_symbols = results["gene_name"].str.strip().str.upper()

    bailey = pd.read_csv(HERE.parent / "Table_S1.csv")
    drivers = bailey.loc[bailey["Cancer"].str.strip().str.upper().eq(bailey_cohort)].copy()
    drivers["Gene"] = drivers["Gene"].str.strip().str.upper()
    drivers["Consensus Score"] = pd.to_numeric(drivers["Consensus Score"], errors="coerce")
    scores_by_symbol = drivers.groupby("Gene")["Consensus Score"].mean()

    # CAMEL stores the primary KEGG symbol. A shared symbol cannot identify one gene ID.
    matched = gene_symbols.isin(scores_by_symbol.index) & ~gene_symbols.duplicated(keep=False)
    scores = gene_symbols.map(scores_by_symbol).where(matched)
    for column, label, suffix in [
        ("p_value", "CAMEL p-value", "_p_value"),
        ("q_value", "CAMEL FDR(p-value)", ""),
    ]:
        values = results[column]
        save_scatter(
            results["delta_means"],
            -np.log10(values.clip(lower=1e-300)),
            scores,
            matched,
            output_stem=HERE / f"scatter_{bailey_cohort.lower()}_consensus_genes_{suffix}",
            names=gene_symbols.fillna(results["gene_id"]),
            background_label=f"Other tested genes (n={(~matched).sum():,})",
            highlight_label=f"Bailey {bailey_cohort} consensus drivers (n={matched.sum():,})",
            fdr_label=label,
            score_label="Bailey consensus score",
            cutoff=THRESHOLD,
            background_size=8,
            background_alpha=0.28,
            highlight_size=45,
        )
        below_threshold = (matched & values.lt(THRESHOLD)).sum()
        print(f"{bailey_cohort} {label} < {THRESHOLD:g}: {below_threshold:,} of {matched.sum():,} Bailey drivers "
              f"among {len(results):,} plotted genes.")


if __name__ == "__main__":
    plot_cohort("pan_cancer", "PANCAN")
    plot_cohort("brca", "BRCA")
