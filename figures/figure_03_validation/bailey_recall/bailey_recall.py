"""
Bailey Recall Analysis
======================
Tests whether PathwayAtlas recovers the cancer-driver pathways reported by
Bailey et al. (2018) in Table S2.

For each (cancer_type, pathway_category) pair that has ≥1 driver gene in S2,
we ask: does PathwayAtlas find that KEGG pathway significant (q<0.05,
delta_means>0)?

Outputs
-------
1. Heatmap:  rows = Bailey pathway categories, cols = cancer types
             green = recalled, red = missed, blue = benign direction, white = no S2 entry
2. Bar chart: per-pathway recall fraction X/N, sorted descending
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "figures" / "figure_03_validation" / "consensus"))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from definitions import FILTERED_RESULTS_DISTANCES_P, FIGURES_P, COLOR_MAP, set_paper_palette
from mappings import s2_cancer_to_mine, s2_pathway_to_hsa

set_paper_palette()

# ── Config ────────────────────────────────────────────────────────────────────
HERE     = Path(__file__).parent
S2_CSV   = PROJECT_ROOT / "figures" / "figure_03_validation" / "consensus" / "Table_S2.csv"
OUT_DIR  = Path(FIGURES_P) / "figure_03_validation" / "bailey_recall"
OUT_DIR.mkdir(parents=True, exist_ok=True)

Q_THRESH = 0.05


# ── Load S2 and build (cancer, pathway_category) pairs ───────────────────────

def load_s2_pairs(s2_csv: Path) -> dict[tuple[str, str], set[str]]:
    """Return {(tcga_code, pathway_category): {gene, ...}} from Table S2."""
    df = pd.read_csv(s2_csv)
    df.columns = [c.strip() for c in df.columns]
    pairs: dict[tuple[str, str], set[str]] = {}
    for _, row in df.iterrows():
        cancer = str(row.get("Cancer type", row.get("Cancer_type", ""))).strip().upper()
        pathway = str(row.get("Pathway", "")).strip()
        gene = str(row.get("Gene", "")).strip()
        if cancer and pathway and gene:
            pairs.setdefault((cancer, pathway), set()).add(gene)
    return pairs


# ── Load PathwayAtlas results for one cancer ─────────────────────────────────

def load_atlas(cancer_file: str) -> pd.DataFrame | None:
    p = Path(FILTERED_RESULTS_DISTANCES_P) / f"{cancer_file}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, on_bad_lines="skip")
    df.columns = df.columns.str.strip()
    df["delta_means"] = pd.to_numeric(df["delta_means"], errors="coerce")
    df["q_value"] = pd.to_numeric(df["q_value"], errors="coerce")
    return df.dropna(subset=["delta_means", "q_value"])


# ── Build recall matrix ───────────────────────────────────────────────────────

STATUS_RECALLED = "Recalled"          # q<Q_THRESH, delta>0
STATUS_BENIGN   = "Found (benign)"    # q<Q_THRESH, delta<0
STATUS_MISSED   = "Missed"            # q>=Q_THRESH (pathway present in analysis)
STATUS_ABSENT   = "Not in analysis"   # pathway KEGG ID not in our results at all
STATUS_NONE     = ""                  # no S2 entry (white in heatmap)


def classify(kegg_ids: list[str], atlas_df: pd.DataFrame) -> str:
    """Given a list of KEGG hsa IDs and the PathwayAtlas results, return status."""
    hits = atlas_df[atlas_df["pathway"].isin(kegg_ids)]
    if hits.empty:
        return STATUS_ABSENT
    sig = hits[hits["q_value"] < Q_THRESH]
    if sig.empty:
        return STATUS_MISSED
    if (sig["delta_means"] > 0).any():
        return STATUS_RECALLED
    return STATUS_BENIGN


def build_recall_matrix() -> pd.DataFrame:
    s2_pairs = load_s2_pairs(S2_CSV)

    # Pathway categories with valid KEGG mapping only
    valid_pathway_cats = {
        cat for cat, ids in s2_pathway_to_hsa.items() if ids is not None
    }

    # Cancer types with valid file mapping and actual result file
    valid_cancers: dict[str, pd.DataFrame] = {}
    for tcga_code, file_name in s2_cancer_to_mine.items():
        if file_name is None:
            continue
        df = load_atlas(file_name)
        if df is not None:
            valid_cancers[tcga_code] = df

    # Build long-form table: one row per (cancer, pathway_category) S2 entry
    records = []
    for (tcga_code, pathway_cat), genes in s2_pairs.items():
        if pathway_cat not in valid_pathway_cats:
            continue
        if tcga_code not in valid_cancers:
            continue
        kegg_ids = s2_pathway_to_hsa[pathway_cat]
        status = classify(kegg_ids, valid_cancers[tcga_code])
        records.append({
            "cancer":      tcga_code,
            "pathway_cat": pathway_cat,
            "n_genes":     len(genes),
            "status":      status,
        })

    return pd.DataFrame(records)


# ── Compute recall rates ──────────────────────────────────────────────────────

def recall_rates(long_df: pd.DataFrame) -> pd.DataFrame:
    """Recall fraction per pathway category across cancer types."""
    rows = []
    for cat, grp in long_df.groupby("pathway_cat"):
        n_total    = len(grp)
        n_recalled = (grp["status"] == STATUS_RECALLED).sum()
        n_benign   = (grp["status"] == STATUS_BENIGN).sum()
        n_missed   = (grp["status"] == STATUS_MISSED).sum()
        n_absent   = (grp["status"] == STATUS_ABSENT).sum()
        # Denominator: cancer types where the pathway is at least in our analysis
        n_denom = n_recalled + n_benign + n_missed
        recall_frac = n_recalled / n_denom if n_denom > 0 else 0.0
        rows.append({
            "pathway_cat":  cat,
            "n_total":      n_total,
            "n_recalled":   n_recalled,
            "n_benign":     n_benign,
            "n_missed":     n_missed,
            "n_absent":     n_absent,
            "n_denom":      n_denom,
            "recall_frac":  recall_frac,
        })
    return pd.DataFrame(rows).sort_values("recall_frac", ascending=False)


# ── Plot 1: Heatmap ───────────────────────────────────────────────────────────

STATUS_ORDER = [STATUS_RECALLED, STATUS_BENIGN, STATUS_MISSED, STATUS_ABSENT, STATUS_NONE]
STATUS_COLORS = {
    STATUS_RECALLED: "#2d7d46",    # deep green
    STATUS_BENIGN:   "#5b8ac9",    # blue
    STATUS_MISSED:   "#c94040",    # red
    STATUS_ABSENT:   "#cccccc",    # light grey
    STATUS_NONE:     "#f5f5f5",    # near white
}
STATUS_NUM = {s: i for i, s in enumerate(STATUS_ORDER)}


def plot_heatmap(long_df: pd.DataFrame, recall_df: pd.DataFrame):
    # Pivot to matrix
    pivot = long_df.pivot_table(
        index="pathway_cat", columns="cancer", values="status", aggfunc="first"
    )

    # Add S2-absent cells as STATUS_NONE
    all_cancers = sorted(long_df["cancer"].unique())
    all_cats    = recall_df["pathway_cat"].tolist()     # already sorted by recall
    pivot = pivot.reindex(index=all_cats, columns=all_cancers, fill_value=STATUS_NONE)

    # Numeric matrix for colormesh
    num_matrix = pivot.map(lambda s: STATUS_NUM.get(s, STATUS_NUM[STATUS_NONE]))

    # Build custom colormap
    from matplotlib.colors import BoundaryNorm, ListedColormap
    cmap_colors = [STATUS_COLORS[s] for s in STATUS_ORDER]
    cmap = ListedColormap(cmap_colors)
    bounds = np.arange(-0.5, len(STATUS_ORDER) + 0.5)
    norm = BoundaryNorm(bounds, cmap.N)

    n_rows = len(all_cats)
    n_cols = len(all_cancers)
    fig_w = max(14, n_cols * 0.55)
    fig_h = max(7, n_rows * 0.52)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    im = ax.pcolormesh(num_matrix.values, cmap=cmap, norm=norm)

    # Gridlines
    ax.set_xticks(np.arange(n_cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Labels
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(all_cancers, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(all_cats, fontsize=9)

    # Recall fraction bar on the right
    ax_bar = ax.inset_axes([1.02, 0, 0.12, 1])
    rec_row = recall_df.set_index("pathway_cat").reindex(all_cats)
    bar_vals = rec_row["recall_frac"].fillna(0).values
    bar_x = np.array([f"{r['n_recalled']}/{r['n_denom']}" for _, r in rec_row.iterrows()])

    y_pos = np.arange(n_rows)
    ax_bar.barh(y_pos, bar_vals, color="#2d7d46", alpha=0.75, height=0.7)
    ax_bar.set_xlim(0, 1.0)
    ax_bar.set_ylim(-0.5, n_rows - 0.5)
    ax_bar.set_yticks([])
    ax_bar.set_xticks([0, 0.5, 1.0])
    ax_bar.set_xticklabels(["0", "0.5", "1"], fontsize=7)
    ax_bar.set_xlabel("Recall", fontsize=8)
    ax_bar.spines[["top", "right"]].set_visible(False)

    # Annotate bars with X/N
    for i, (val, label) in enumerate(zip(bar_vals, bar_x)):
        ax_bar.text(val + 0.03, i, label, va="center", fontsize=6.5, color="#333333")

    # Legend
    legend_patches = [
        mpatches.Patch(color=STATUS_COLORS[STATUS_RECALLED], label="Recalled (q<0.05, Δμ>0)"),
        mpatches.Patch(color=STATUS_COLORS[STATUS_BENIGN],   label="Found benign direction"),
        mpatches.Patch(color=STATUS_COLORS[STATUS_MISSED],   label="Missed (q≥0.05)"),
        mpatches.Patch(color=STATUS_COLORS[STATUS_ABSENT],   label="Not covered in analysis"),
        mpatches.Patch(color=STATUS_COLORS[STATUS_NONE],     label="No S2 entry"),
    ]
    ax.legend(handles=legend_patches, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), ncol=5, fontsize=8.5,
              frameon=True, fancybox=True)

    overall_recall = long_df[long_df["status"].isin([STATUS_RECALLED, STATUS_MISSED, STATUS_BENIGN])].copy()
    n_rec = (overall_recall["status"] == STATUS_RECALLED).sum()
    n_den = len(overall_recall)
    ax.set_title(
        f"PathwayAtlas Recall of Bailey et al. (2018) Cancer Driver Pathways\n"
        f"Overall recall: {n_rec}/{n_den} = {n_rec/n_den:.1%}  (q<{Q_THRESH}, Δμ>0)",
        fontsize=12, pad=14, fontweight="bold",
    )
    ax.set_xlabel("Cancer type (TCGA code)", fontsize=10, labelpad=10)
    ax.set_ylabel("Bailey pathway category", fontsize=10, labelpad=8)

    fig.tight_layout()
    out = OUT_DIR / "bailey_recall_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Plot 2: Summary bar chart ─────────────────────────────────────────────────

def plot_bar(recall_df: pd.DataFrame):
    df = recall_df.copy()
    n = len(df)

    fig, ax = plt.subplots(figsize=(8, max(4, n * 0.42)))

    y = np.arange(n)
    colors = [STATUS_COLORS[STATUS_RECALLED] if f > 0.5 else
              "#e88a30" if f > 0.25 else
              STATUS_COLORS[STATUS_MISSED]
              for f in df["recall_frac"]]

    ax.barh(y, df["recall_frac"].values, color=colors, alpha=0.85, height=0.65)

    # X/N labels
    for j, (_, row) in enumerate(df.iterrows()):
        ax.text(
            row["recall_frac"] + 0.01,
            j,
            f"{row['n_recalled']}/{row['n_denom']}",
            va="center", fontsize=8, color="#222222",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(df["pathway_cat"].values, fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Recall fraction (PathwayAtlas q<0.05, Δμ>0)", fontsize=10)
    ax.axvline(0.5, color="#888888", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        "Recall of Bailey et al. (2018) Driver Pathways by PathwayAtlas\n"
        "(sorted by recall fraction; X/N = recalled / analysed cancer types)",
        fontsize=11, pad=10,
    )

    fig.tight_layout()
    out = OUT_DIR / "bailey_recall_bar.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Building recall matrix…")
    long_df = build_recall_matrix()
    long_df.to_csv(OUT_DIR / "recall_matrix.csv", index=False)
    print(f"  {len(long_df)} (cancer, pathway) pairs")

    recall_df = recall_rates(long_df)
    recall_df.to_csv(OUT_DIR / "recall_rates.csv", index=False)

    overall = long_df[long_df["status"] != STATUS_NONE]
    n_rec = (overall["status"] == STATUS_RECALLED).sum()
    n_cov = overall["status"].isin([STATUS_RECALLED, STATUS_MISSED, STATUS_BENIGN]).sum()
    print(f"\nOverall recall: {n_rec}/{n_cov} = {n_rec/n_cov:.1%}")
    print("\nPer-pathway recall:")
    print(recall_df[["pathway_cat", "n_recalled", "n_denom", "recall_frac"]].to_string(index=False))

    print("\nPlotting heatmap…")
    plot_heatmap(long_df, recall_df)

    print("Plotting bar chart…")
    plot_bar(recall_df)

    print("Done.")


if __name__ == "__main__":
    main()
