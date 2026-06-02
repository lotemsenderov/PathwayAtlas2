"""
Effect-similarity minus gene-overlap heatmap:
  rows    = Bailey et al. (2018) known cancer pathways
  columns = non-Bailey pathways in the analysis

High values (warm) = behaves like a known cancer pathway but shares few genes
                     → novel, independently acting pathway

Source matrices are the precomputed CSVs from p12B_pathway_effect_vs_similarity.py.
"""
from pathlib import Path
import sys
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list
from scipy.spatial.distance import squareform

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "figures" / "figure_03_validation" / "consensus"))

from definitions import (
    FIGURES_P,
    FILTERED_KEGG_PATHWAY_METADATA_FILE, KEGG_PATHWAY_METADATA_FILE,
    COLOR_MAP, set_paper_palette,
)
from mappings import pathway_name_to_hsa_ids

set_paper_palette()

# ── Config ────────────────────────────────────────────────────────────────────
MATRIX_DIR  = Path(FIGURES_P) / "figure_04_prioritization" / "effect_vs_similarity"
OUT_DIR     = Path(FIGURES_P) / "figure_04_prioritization" / "low_overlap_similarity"
TOP_N_COLS  = 50     # non-Bailey columns to display (top by max contrast row-wise)
MIN_CONTRAST = -1.0  # no floor filter, show full range

# ── Pathway names from metadata ───────────────────────────────────────────────

def load_pathway_names() -> dict[str, str]:
    meta_path = (
        FILTERED_KEGG_PATHWAY_METADATA_FILE
        if Path(FILTERED_KEGG_PATHWAY_METADATA_FILE).exists()
        else KEGG_PATHWAY_METADATA_FILE
    )
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    names = {}
    for pid, entry in metadata.items():
        if not isinstance(entry, dict):
            continue
        name = entry.get("name") or entry.get("pathway_name") or str(pid)
        name = str(name).split(" - Homo")[0].strip()
        names[str(pid)] = name
    return names


def _shorten(name: str, maxlen: int = 45) -> str:
    return name if len(name) <= maxlen else name[:maxlen - 1] + "…"


# ── Load precomputed matrices ─────────────────────────────────────────────────

def load_matrices() -> tuple[pd.DataFrame, pd.DataFrame]:
    sim_path = MATRIX_DIR / "pathway_effect_similarity_matrix.csv"
    ovl_path = MATRIX_DIR / "pathway_overlap_fraction_matrix.csv"
    if not sim_path.exists() or not ovl_path.exists():
        raise FileNotFoundError(
            f"Precomputed matrices not found in {MATRIX_DIR}. "
            "Run figures/figure_04_prioritization/effect_vs_similarity/effect_vs_similarity.py first."
        )
    sim = pd.read_csv(sim_path, index_col=0)
    ovl = pd.read_csv(ovl_path, index_col=0)
    return sim, ovl


# ── Clustering helper ─────────────────────────────────────────────────────────

def _cluster_order(df: pd.DataFrame, axis: int) -> list[int]:
    """Return row (axis=0) or column (axis=1) order from average-linkage clustering."""
    data = df.values if axis == 0 else df.T.values
    if data.shape[0] < 2:
        return list(range(data.shape[0]))
    # Replace NaN with column/row mean so linkage doesn't blow up
    col_means = np.nanmean(data, axis=0)
    inds = np.where(np.isnan(data))
    data_filled = data.copy()
    data_filled[inds] = np.take(col_means, inds[1])
    Z = linkage(data_filled, method="average", metric="euclidean")
    return list(leaves_list(Z))


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading pathway names…")
    names = load_pathway_names()

    print("Loading precomputed matrices…")
    sim, ovl = load_matrices()

    # Align (should already be aligned, but be safe)
    common = sim.index.intersection(ovl.index).intersection(sim.columns).intersection(ovl.columns)
    sim = sim.loc[common, common]
    ovl = ovl.loc[common, common]
    contrast = sim - ovl

    # ── Split Bailey vs non-Bailey ────────────────────────────────────────────
    bailey_ids = {
        hid
        for hids in pathway_name_to_hsa_ids.values()
        if hids
        for hid in hids
    }

    row_ids = [pid for pid in common if pid in bailey_ids]
    col_ids = [pid for pid in common if pid not in bailey_ids]

    if not row_ids:
        raise ValueError("No Bailey pathway IDs found in the matrix.")
    if not col_ids:
        raise ValueError("No non-Bailey pathway IDs found in the matrix.")

    print(f"  {len(row_ids)} Bailey rows, {len(col_ids)} non-Bailey columns")

    # ── Select top-N non-Bailey columns ───────────────────────────────────────
    sub = contrast.loc[row_ids, col_ids]
    col_score = sub.max(axis=0)                   # highest contrast any Bailey row achieves
    top_cols  = col_score.nlargest(TOP_N_COLS).index.tolist()
    sub       = sub[top_cols].copy()

    print(f"  Keeping top {len(top_cols)} non-Bailey columns by max contrast")

    # ── Cluster both axes ─────────────────────────────────────────────────────
    row_order = _cluster_order(sub, axis=0)
    col_order = _cluster_order(sub, axis=1)
    sub = sub.iloc[row_order, col_order]

    # ── Axis labels ───────────────────────────────────────────────────────────
    row_labels = [_shorten(names.get(pid, pid)) for pid in sub.index]
    col_labels = [_shorten(names.get(pid, pid), 38) for pid in sub.columns]

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig_w = max(18, len(top_cols) * 0.38)
    fig_h = max(10, len(row_ids)  * 0.42)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # Diverging colormap: white at 0, warm for positive (similar but novel),
    # cool for negative (dissimilar)
    vabs = max(abs(sub.stack().dropna()).quantile(0.98), 0.3)
    cmap = sns.diverging_palette(220, 10, as_cmap=True)   # blue–white–red

    sns.heatmap(
        sub,
        ax=ax,
        cmap=cmap,
        vmin=-vabs,
        vmax=vabs,
        center=0,
        linewidths=0.25,
        linecolor="#e8e8e8",
        xticklabels=col_labels,
        yticklabels=row_labels,
        cbar_kws={"label": "Effect similarity − Gene overlap", "shrink": 0.55},
    )

    ax.set_xticklabels(ax.get_xticklabels(), rotation=55, ha="right", fontsize=7.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0,  fontsize=8.5)
    ax.set_xlabel("Non-Bailey pathways  →  novel candidates", fontsize=11, labelpad=10)
    ax.set_ylabel("Bailey et al. (2018) cancer pathways", fontsize=11, labelpad=8)

    # Colorbar label font
    ax.collections[0].colorbar.ax.tick_params(labelsize=9)
    ax.collections[0].colorbar.set_label(
        "Effect similarity − Gene overlap", fontsize=10
    )

    fig.suptitle(
        "Similar Behavior, Low Gene Overlap:\n"
        "Novel pathways (columns) vs. known cancer pathways (rows)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()

    out = OUT_DIR / "low_overlap_similarity_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")

    # ── Also save the backing data ────────────────────────────────────────────
    sub.index   = [names.get(p, p) for p in sub.index]
    sub.columns = [names.get(p, p) for p in sub.columns]
    csv_out = OUT_DIR / "low_overlap_similarity_matrix.csv"
    sub.to_csv(csv_out)
    print(f"  → {csv_out}")
    print("Done.")


if __name__ == "__main__":
    main()
