"""
Gene-level delta_means distribution for Ferroptosis (hsa04216).
Two side-by-side violins: pan_cancer and brca.
"""

import os
import pickle
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import (
    COLOR_MAP,
    KEGG_GENES_P,
    KEGG_PATHWAY_METADATA_FILE,
    FIGURES_P,
    RESULTS_DISTANCES_P,
    RESULTS_P,
    pjoin,
    set_paper_palette,
)

PATHWAY_ID           = "hsa04216"
CANCER_TYPE          = "brca"
RESULTS_GENE_LEVEL_P = pjoin(RESULTS_P, "gene_level_results")

_gene_symbol_cache: dict[str, str] = {}


def get_gene_symbol(gene_id: str) -> str:
    if gene_id in _gene_symbol_cache:
        return _gene_symbol_cache[gene_id]
    fname = gene_id.replace(":", "_") + ".pickle"
    fpath = pjoin(KEGG_GENES_P, fname)
    symbol = gene_id
    if os.path.exists(fpath):
        with open(fpath, "rb") as f:
            g = pickle.load(f)
        names = g.get("ref_names") or []
        if names:
            symbol = names[0].rstrip(",").strip()
    _gene_symbol_cache[gene_id] = symbol
    return symbol


def get_gene_color(q_val):
    try:
        q_val = float(q_val)
    except (ValueError, TypeError):
        return "#a8a8a8"
    if pd.isna(q_val):
        return "#a8a8a8"
    elif q_val > 0.05:
        return COLOR_MAP["non-significant"]
    else:
        return COLOR_MAP["significant"]


if __name__ == "__main__":
    set_paper_palette()

    with open(KEGG_PATHWAY_METADATA_FILE, "rb") as f:
        pathway_metadata = pickle.load(f)

    meta = pathway_metadata.get(PATHWAY_ID, {})
    pathway_genes = set(meta.get("genes_ids", []))
    pathway_name = meta.get("name", PATHWAY_ID) if isinstance(meta, dict) else PATHWAY_ID
    pathway_name = pathway_name.split(" - ")[0]

    # Pathway-level delta and q for brca
    pathway_df = pd.read_csv(pjoin(RESULTS_DISTANCES_P, f"{CANCER_TYPE}.csv"))
    row = pathway_df[pathway_df["pathway"] == PATHWAY_ID]
    p_delta = row["delta_means"].values[0] if not row.empty else np.nan
    p_q     = row["q_value"].values[0]     if not row.empty else np.nan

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

    # Restrict to pathway genes
    all_pg       = gene_df_unfiltered[gene_df_unfiltered.index.isin(pathway_genes)].copy()
    sufficient   = all_pg[ all_pg.index.isin(filtered_gene_ids)].copy()
    insufficient = all_pg[~all_pg.index.isin(filtered_gene_ids)].copy()

    sufficient["q_value"]   = sufficient.index.map(filtered_df["q_value"])
    sufficient["dot_size"]  = np.log2(2 + sufficient["num_mutations"]) * 65
    sufficient["dot_color"] = sufficient["q_value"].apply(get_gene_color)
    insufficient["dot_size"] = np.log2(
        2 + insufficient.get("num_mutations", pd.Series(0, index=insufficient.index))
    ) * 65

    print(f"brca: {len(sufficient)} sufficient genes, {len(insufficient)} insufficient, "
          f"pathway Δμ={p_delta:.4f} q={p_q:.2e}")

    fig, ax = plt.subplots(figsize=(10, 6))

    # Horizontal violin over sufficient genes
    if not sufficient.empty:
        sns.violinplot(
            x=sufficient["delta_means"], ax=ax,
            color=COLOR_MAP["light-green"], inner=None, alpha=0.3,
        )

    # Sufficient dots
    if not sufficient.empty:
        jitter = np.random.default_rng(42).uniform(-0.15, 0.15, size=len(sufficient))
        sufficient["_jitter"] = jitter
        ax.scatter(
            x=sufficient["delta_means"], y=jitter,
            s=sufficient["dot_size"], c=sufficient["dot_color"],
            alpha=0.8, edgecolors="white", linewidths=0.5, zorder=5,
        )

    # Insufficient dots (hollow, thicker edge)
    if not insufficient.empty:
        jitter_ins = np.random.default_rng(43).uniform(-0.15, 0.15, size=len(insufficient))
        ax.scatter(
            x=insufficient["delta_means"], y=jitter_ins,
            s=insufficient["dot_size"],
            facecolors="none", edgecolors=COLOR_MAP["grey"],
            linewidths=2.5, alpha=0.7, zorder=4,
        )

    # Pathway-level star
    ax.scatter(
        [p_delta], [0], color=COLOR_MAP["red"], s=650, marker="*",
        edgecolors="black", zorder=10,
    )

    # Pathway stats annotation (top-left) — q-value line in bold
    q_str  = f"{p_q:.2e}"      if not pd.isna(p_q)    else "N/A"
    dm_str = f"{p_delta:+.4f}" if not pd.isna(p_delta) else "N/A"
    # Invisible text just to size and draw the shared bbox
    ax.text(
        0.03, 0.97, f"Pathway Δμ = {dm_str}\nq-value = {q_str}",
        transform=ax.transAxes, fontsize=14, va="top", ha="left",
        color="none",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.85, ec="#CCCCCC"),
        zorder=4,
    )
    # Line 1 — normal weight
    ax.text(
        0.03, 0.97, f"Pathway Δμ = {dm_str}",
        transform=ax.transAxes, fontsize=14, va="top", ha="left", zorder=5,
    )
    # Line 2 — bold (leading newline shifts to second-line position)
    ax.text(
        0.03, 0.97, f"\nq-value = {q_str}",
        transform=ax.transAxes, fontsize=14, va="top", ha="left",
        fontweight="bold", zorder=5,
    )

    ax.axvline(0, color="black", linestyle="--", alpha=0.3)
    ax.set_title(
        f"{pathway_name} — BRCA\n"
        f"({len(insufficient)} / {len(sufficient) + len(insufficient)} genes with insufficient data)",
        fontsize=15,
    )
    ax.set_xlabel("𝔼(Cancer)-𝔼(Background)", fontsize=14)
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=13)

    legend_elements = [
        mlines.Line2D([0], [0], marker="o", color="w", label="q > 0.05",
                      markerfacecolor=COLOR_MAP["non-significant"], markersize=14),
        mlines.Line2D([0], [0], marker="o", color="w", label="q < 0.05",
                      markerfacecolor=COLOR_MAP["significant"], markersize=14),
        mlines.Line2D([0], [0], marker="o", color="w", label="Insufficient data",
                      markerfacecolor="none", markeredgecolor=COLOR_MAP["grey"],
                      markeredgewidth=2.5, markersize=10),
        mlines.Line2D([0], [0], marker="*", color="w", label="Pathway Δμ",
                      markerfacecolor=COLOR_MAP["red"], markersize=16, markeredgecolor="black"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", title=None,
              fontsize=14, title_fontsize=14)

    plt.tight_layout()
    out_path = pjoin(FIGURES_P, "p9_gene_level_violin_ferroptosis.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved → {out_path}")
