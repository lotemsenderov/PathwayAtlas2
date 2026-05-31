"""
Bar chart of gene counts by category for Ferroptosis (hsa04216) — BRCA.
Three bars: Insufficient data | Insignificant (q > 0.05) | Significant (q < 0.05)
"""

import os
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import (
    COLOR_MAP,
    KEGG_PATHWAY_METADATA_FILE,
    FIGURES_P,
    RESULTS_P,
    pjoin,
    set_paper_palette,
)

PATHWAY_ID           = "hsa04216"
CANCER_TYPE          = "brca"
RESULTS_GENE_LEVEL_P = pjoin(RESULTS_P, "gene_level_results")


if __name__ == "__main__":
    set_paper_palette()

    with open(KEGG_PATHWAY_METADATA_FILE, "rb") as f:
        pathway_metadata = pickle.load(f)

    meta = pathway_metadata.get(PATHWAY_ID, {})
    pathway_genes = set(meta.get("genes_ids", []))
    pathway_name = meta.get("name", PATHWAY_ID) if isinstance(meta, dict) else PATHWAY_ID
    pathway_name = pathway_name.split(" - ")[0]

    # Gene-level data
    gene_df_unfiltered = pd.read_csv(
        pjoin(f"{RESULTS_GENE_LEVEL_P}_unfiltered", f"{CANCER_TYPE}_gene_distances.csv")
    ).set_index("gene_id")

    filtered_df = pd.read_csv(
        pjoin(RESULTS_GENE_LEVEL_P, f"{CANCER_TYPE}_gene_distances.csv")
    )
    filtered_df.columns = filtered_df.columns.str.strip()
    filtered_df = filtered_df.set_index("gene_id")
    filtered_df["q_value"] = pd.to_numeric(filtered_df["q_value"], errors="coerce")
    filtered_gene_ids = set(filtered_df.index)

    all_pg       = gene_df_unfiltered[gene_df_unfiltered.index.isin(pathway_genes)].copy()
    sufficient   = all_pg[ all_pg.index.isin(filtered_gene_ids)].copy()
    insufficient = all_pg[~all_pg.index.isin(filtered_gene_ids)].copy()

    sufficient["q_value"] = sufficient.index.map(filtered_df["q_value"])

    n_insuf  = len(insufficient)
    n_nonsig = int((sufficient["q_value"] > 0.05).sum())
    n_sig    = int((sufficient["q_value"] <= 0.05).sum())

    labels = ["Insufficient\ndata", "Insignificant\n(q > 0.05)", "Significant\n(q < 0.05)"]
    counts = [n_insuf, n_nonsig, n_sig]
    colors = [COLOR_MAP["grey"], COLOR_MAP["non-significant"], COLOR_MAP["significant"]]

    fig, ax = plt.subplots(figsize=(5, 6))

    bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="white", linewidth=0.8)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            str(count),
            ha="center", va="bottom", fontsize=18, fontweight="bold",
        )

    ax.set_ylabel("Number of genes", fontsize=18)
    ax.set_title(None)
    ax.tick_params(axis="x", labelsize=15)
    ax.tick_params(axis="y", labelsize=12)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    out_path = pjoin(FIGURES_P, "p9_gene_level_bar_ferroptosis.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved → {out_path}")
