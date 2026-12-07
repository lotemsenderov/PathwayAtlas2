"""
Cancer specificity plot.

For each pathway:
  X = number of significant cancer types  (breadth)
  Y = max Δμ  OR  max −log₁₀(q)          (strength)

Two separate PNGs:
  specificity_delta.png   — Y = max Δμ across significant cancers
  specificity_neglogq.png — Y = max −log₁₀(q) across all cancers

Regions:
  top-left  → cancer-specific hits  (few cancers, strong signal)
  top-right → recurrent hits        (many cancers, strong signal)
"""
from pathlib import Path
import sys
import os
import glob
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import seaborn as sns
from adjustText import adjust_text

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import (
    RESULTS_DISTANCES_P, FIGURES_P, COLOR_MAP, set_paper_palette,
    FILTERED_KEGG_PATHWAY_METADATA_FILE,
)

set_paper_palette()

OUT_DIR  = Path(FIGURES_P) / "figure_04_prioritization" / "cancer_specificity"
Q_THRESH = 0.05

# How many pathway labels to annotate in each figure
N_LABEL_SPECIFIC  = 5   # top by Y among low-x pathways
N_LABEL_RECURRENT = 5   # top by Y among high-x pathways

FS_LABEL = 19
FS_TICK  = 14
FS_ANNOT =  12

PATHOGENIC_COLOR = COLOR_MAP["pathogenic"]

def _spec_cmap():
    return mcolors.LinearSegmentedColormap.from_list(
        "_spec",
        [COLOR_MAP.get("non-significant", "#D97A2B"),
         COLOR_MAP.get("yellow", "#E8C84A"),
         COLOR_MAP.get("purple", "#7B5EA7")],
    )

# ── Data loading ──────────────────────────────────────────────────────────────

def _clean_name(raw: str) -> str:
    for suffix in [" - Homo sapiens (human)", " - Homo sapiens"]:
        if isinstance(raw, str) and raw.endswith(suffix):
            raw = raw[: -len(suffix)]
    return raw.strip() if isinstance(raw, str) else str(raw)


def load_data() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(RESULTS_DISTANCES_P, "*.csv")))
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, on_bad_lines="skip")
        except Exception:
            continue
        if df.empty or "delta_means" not in df.columns or "q_value" not in df.columns:
            continue
        df["cancer"] = os.path.splitext(os.path.basename(f))[0]
        dfs.append(df)

    if not dfs:
        raise RuntimeError(f"No valid CSVs in {RESULTS_DISTANCES_P}")

    all_df = pd.concat(dfs, ignore_index=True)
    all_df["delta_means"] = pd.to_numeric(all_df["delta_means"], errors="coerce")
    all_df["q_value"]     = pd.to_numeric(all_df["q_value"],     errors="coerce")
    if "pathway_name" in all_df.columns:
        all_df["pathway_name"] = all_df["pathway_name"].apply(_clean_name)
    else:
        all_df["pathway_name"] = all_df["pathway"]
    return all_df.dropna(subset=["delta_means", "q_value"])


def build_summary(all_df: pd.DataFrame) -> pd.DataFrame:
    sig = all_df[all_df["q_value"] < Q_THRESH]
    eps = all_df["q_value"].replace(0, np.nan).min(skipna=True) / 10

    grp_all = all_df.groupby("pathway")
    grp_sig = sig.groupby("pathway")

    summary = pd.DataFrame({
        "pathway_name":     grp_all["pathway_name"].first(),
        "n_sig_cancers":    grp_sig["cancer"].nunique(),
        "n_cancers_tested": grp_all["cancer"].nunique(),
        "max_delta":        grp_sig["delta_means"].max(),
        "max_neg_logq":     grp_all.apply(
            lambda g: (-np.log10(g["q_value"].clip(lower=eps))).max(),
            include_groups=False,
        ),
    }).fillna({"n_sig_cancers": 0, "max_delta": np.nan})

    summary["sig_fraction"] = (
        summary["n_sig_cancers"] / summary["n_cancers_tested"].replace(0, np.nan)
    )

    # print pathways with 1 significant cancer type, sorted by max_delta, with the cancer they are significant in
    print("     Pathways with exactly 1 significant cancer type:")
    for pid, row in summary[summary["n_sig_cancers"] == 1].sort_values("max_delta", ascending=False).iterrows():
        cancer = sig[sig["pathway"] == pid]["cancer"].iloc[0]
        print(f"            {row['pathway_name']}: {cancer} (Δμ={row['max_delta']:.3f})")

    return summary[summary["n_sig_cancers"] > 0].copy()


# ── Shared plot helper ────────────────────────────────────────────────────────
TYPE_DELTA = "delta_means"
TYPE_NEGLOGQ = "neg_logq"

def _make_fig(
    summary: pd.DataFrame,
    y_col: str,
    y_label: str,
    out_name: str,
    n_cancers_total: int,
    show_labels: bool = True,
    type: str = TYPE_DELTA,
    xlim: tuple | None = None,
    ylim: tuple[float, float] | None = None,
    n_top_labels: int | None = None,
) -> None:
    df = summary.dropna(subset=[y_col, "sig_fraction"]).copy()

    x = df["sig_fraction"].values
    y = df[y_col].values

    # Colour by sig_fraction: orange → yellow → purple
    cmap = _spec_cmap()
    
    norm = mcolors.Normalize(vmin=0, vmax=1)
    colors = cmap(norm(x))

    fig, ax = plt.subplots(figsize=(10, 7))

    sc = ax.scatter(
        x, y,
        c=x,
        cmap=cmap,
        norm=norm,
        s=100,
        linewidths=0.5,
        edgecolors="#555555",
        zorder=3,
        alpha=0.85,
    )

    # Colorbar
    # cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.025, aspect=28)
    # cbar.set_label("Number of significant cancers", fontsize=10)
    # cbar.ax.tick_params(labelsize=9)
    # cbar.locator = plt.MaxNLocator(integer=True)
    # cbar.update_ticks()

    # ── Region shading ────────────────────────────────────────────────────────
    x_mid = np.median(x)
    y_mid = np.percentile(y, 60)

    # ax.axvline(x_mid, color="#cccccc", linewidth=1, linestyle="--", zorder=1)
    # ax.axhline(y_mid, color="#cccccc", linewidth=1, linestyle="--", zorder=1)

    ax_kw = dict(transform=ax.transAxes, fontsize=10, alpha=0.55, fontstyle="italic")
    # ax.text(0.02, 0.97, "Cancer-specific hits", va="top", ha="left",
    #         color="#444444", **ax_kw)
    # ax.text(0.98, 0.97, "Recurrent hits", va="top", ha="right",
    #         color=PATHOGENIC_COLOR, **ax_kw)

    # ── Axes limits (set BEFORE adjust_text so it respects boundaries) ───────
    x_lo, x_hi_lim = xlim if xlim is not None else (-0.02, 1.05)
    x_hi = xlim[1] if xlim is not None else np.inf
    visible_mask = x <= x_hi
    visible_y = y[visible_mask] if visible_mask.any() else y

    if type == TYPE_DELTA:
        ax.set_xlim(x_lo, x_hi_lim)
        ax.set_ylim(-0.1, visible_y.max() * 1.1 if len(visible_y) else 0.1)
    elif type == TYPE_NEGLOGQ:
        ax.set_xlim(x_lo, x_hi_lim)
        ax.set_ylim(0, visible_y.max() * 1.1 if len(visible_y) else 1)

    if ylim is not None:
        ax.set_ylim(*ylim)
        visible_mask &= (y >= ylim[0]) & (y <= ylim[1])

    # ── Label selection ───────────────────────────────────────────────────────
    # Restrict candidates to points within the visible axes limits
    x_mid_visible = np.median(x[visible_mask]) if visible_mask.any() else x_mid
    specific_mask  = visible_mask & (x <= x_mid_visible)
    recurrent_mask = visible_mask & (x >  x_mid_visible)

    if show_labels:
        def top_idx(mask, n):
            sub = np.where(mask)[0]
            return sub[np.argsort(y[sub])[::-1][:n]]

        if n_top_labels is None:
            label_idx = np.union1d(
                top_idx(specific_mask, N_LABEL_SPECIFIC),
                top_idx(recurrent_mask, N_LABEL_RECURRENT),
            )
        else:
            label_idx = top_idx(visible_mask, n_top_labels)

        texts = []
        for i in label_idx:
            name = df["pathway_name"].iloc[i]
            if len(name) > 40:
                name = name[:39] + "…"
            texts.append(
                ax.text(
                    x[i], y[i], name,
                    fontsize=FS_ANNOT,
                    color="#222222",
                    ha="center",
                    va="bottom",
                    zorder=5,
                )
            )

        adjust_text(
            texts,
            x=x[label_idx],
            y=y[label_idx],
            ax=ax,
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7),
            expand=(1.2, 1.4),
            force_text=(0.4, 0.6),
        )

        # Re-apply limits after adjust_text (it can nudge them)
        ax.set_xlim(x_lo, x_hi_lim)

    # ── Axis labels ───────────────────────────────────────────────────────────
    ax.set_xlabel(
        "Fraction of tested cancer types with significant pathway  (FDR(p-value) < 0.05)",
        fontsize=FS_LABEL, labelpad=8,
    )
    ax.set_ylabel(y_label, fontsize=FS_LABEL, labelpad=8)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.tick_params(labelsize=FS_TICK)
    
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(linestyle=":", alpha=0.35, zorder=0)

    fig.tight_layout()
    out = OUT_DIR / out_name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(Path(out).with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Labeled-pathways bar chart ────────────────────────────────────────────────

def plot_labeled_bar(summary: pd.DataFrame, n_cancers_total: int) -> None:
    df = summary.dropna(subset=["max_delta"]).copy()
    x_vals = df["n_sig_cancers"].values
    y_vals = df["max_delta"].values

    x_mid = np.median(x_vals)
    specific_mask  = x_vals <= x_mid
    recurrent_mask = x_vals > x_mid

    def top_idx(mask, n):
        sub = np.where(mask)[0]
        return sub[np.argsort(y_vals[sub])[::-1][:n]]

    label_idx = np.union1d(
        top_idx(specific_mask,  N_LABEL_SPECIFIC),
        top_idx(recurrent_mask, N_LABEL_RECURRENT),
    )

    plot_df = (
        df.iloc[label_idx]
        .sort_values(["n_sig_cancers", "max_delta"], ascending=[True, True])
        .reset_index(drop=True)
    )
    plot_df["pathway_name"] = plot_df["pathway_name"].apply(_clean_name)
    n = len(plot_df)
    y_pos = np.arange(n)

    # Color bars the same way as the scatter: by sig_fraction
    cmap = _spec_cmap()
    norm = mcolors.Normalize(vmin=0, vmax=1)
    bar_colors = cmap(norm(plot_df["sig_fraction"].values))

    fig, ax = plt.subplots(figsize=(9, max(6, n * 0.38)))

    ax.barh(y_pos, plot_df["n_sig_cancers"].values,
            color=bar_colors, alpha=0.85, height=0.65,
            edgecolor="#555555", linewidth=0.4)
    ax.set_xlabel("Significant cancer types", fontsize=FS_LABEL - 1, labelpad=6)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=FS_TICK - 1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["pathway_name"].values, fontsize=11)

    fig.tight_layout()
    out = OUT_DIR / "labeled_pathways_bar.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(Path(out).with_suffix(".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Shared helpers for plots 1–4 ─────────────────────────────────────────────

_FUNC_KEYWORDS: list[tuple[str, list[str]]] = [
    ("Cell Cycle",    ["cell cycle", "mitosis", "meiosis", "chromosome"]),
    ("DNA Repair",    ["dna repair", "replication", "mismatch", "excision", "fanconi"]),
    ("Apoptosis",     ["apoptosis", "p53", "cell death", "autophagy"]),
    ("Signaling",     ["signaling", "mapk", "pi3k", "wnt", "hippo", "tgf", "notch",
                       "jak", "erbb", "foxo", "nf-kappa", "toll-like", "ras"]),
    ("Metabolism",    ["metabolism", "glycolysis", "oxidative phosphorylation",
                       "fatty acid", "amino acid", "citrate", "purine", "pyrimidine"]),
    ("Immune",        ["immune", "cytokine", "interleukin", "complement", "antigen",
                       "lymphocyte", "t cell", "b cell"]),
    ("Cell Adhesion", ["adhesion", "focal", "extracellular matrix", "integrin"]),
]

_CAT_PALETTE: dict[str, str] = {
    "Cell Cycle":    COLOR_MAP.get("significant",     "#7B5EA7"),
    "DNA Repair":    COLOR_MAP.get("teal",            "#2AAFB5"),
    "Apoptosis":     COLOR_MAP.get("pathogenic",      "#CB7673"),
    "Signaling":     COLOR_MAP.get("non-significant", "#D97A2B"),
    "Metabolism":    COLOR_MAP.get("benign",          "#447D68"),
    "Immune":        COLOR_MAP.get("pink",            "#F3B8BA"),
    "Cell Adhesion": COLOR_MAP.get("yellow",          "#E8C84A"),
    "Other":         COLOR_MAP.get("grey",            "#787A91"),
}


def _assign_category(name: str) -> str:
    n = name.lower()
    for cat, keywords in _FUNC_KEYWORDS:
        if any(kw in n for kw in keywords):
            return cat
    return "Other"


def _load_n_genes() -> dict[str, int]:
    """Returns {pathway_id: n_genes} from KEGG filtered metadata, or {} on failure."""
    try:
        with open(FILTERED_KEGG_PATHWAY_METADATA_FILE, "rb") as fh:
            meta = pickle.load(fh)
        return {pid: len(entry.get("genes_ids", [])) for pid, entry in meta.items()}
    except Exception:
        return {}


def _labeled_selection(summary: pd.DataFrame) -> pd.DataFrame:
    """Same pathway selection used by plot_labeled_bar — avoids duplicating the logic."""
    df = summary.dropna(subset=["max_delta"]).copy()
    x_vals = df["n_sig_cancers"].values
    y_vals = df["max_delta"].values
    x_mid  = np.median(x_vals)

    def top_idx(mask, n):
        sub = np.where(mask)[0]
        return sub[np.argsort(y_vals[sub])[::-1][:n]]

    idx = np.union1d(
        top_idx(x_vals <= x_mid, N_LABEL_SPECIFIC),
        top_idx(x_vals > x_mid,  N_LABEL_RECURRENT),
    )
    return df.iloc[idx].copy()


# ── Plot 1: Heatmap of Prominence ─────────────────────────────────────────────

def plot_prominence_heatmap(summary: pd.DataFrame, all_df: pd.DataFrame,
                            n_cancers_total: int) -> None:
    """
    Heatmap: top labeled pathways (rows) × cancers (columns).
    Rows grouped into Pan-Cancer / Tissue-Specific / Rare tiers.
    Cell value = Δμ where q < Q_THRESH, blank otherwise.
    """
    sel = _labeled_selection(summary)

    def _tier(n):
        if n >= n_cancers_total * 0.6: return "Pan-Cancer"
        if n >= 3:                     return "Tissue-Specific"
        return "Rare"

    sel["tier"] = sel["n_sig_cancers"].apply(_tier)
    tier_order  = ["Pan-Cancer", "Tissue-Specific", "Rare"]
    tier_colors = {
        "Pan-Cancer":      PATHOGENIC_COLOR,
        "Tissue-Specific": COLOR_MAP.get("teal",  "#2AAFB5"),
        "Rare":            COLOR_MAP.get("grey",  "#787A91"),
    }
    ordered = pd.concat(
        [sel[sel["tier"] == t].sort_values("max_delta", ascending=False)
         for t in tier_order if (sel["tier"] == t).any()]
    )

    sig_df = all_df[all_df["q_value"] < Q_THRESH]
    pivot = (
        sig_df[sig_df["pathway"].isin(ordered.index)]
        .pivot_table(index="pathway", columns="cancer",
                     values="delta_means", aggfunc="mean")
        .reindex(ordered.index)
    )
    pivot = pivot[pivot.notna().sum().sort_values(ascending=False).index]

    n_rows, n_cols = pivot.shape
    fig, ax = plt.subplots(figsize=(max(10, n_cols * 0.55), max(6, n_rows * 0.40)))

    vmax = float(np.nanpercentile(np.abs(pivot.values), 95)) or 0.1
    im = ax.imshow(pivot.fillna(0).values, aspect="auto",
                   cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    plt.colorbar(im, ax=ax, fraction=0.018, pad=0.02, label=r"$\Delta\mu$")

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(ordered["pathway_name"].values, fontsize=8)

    # Tier separators and right-side labels
    y_cursor = 0
    for t in tier_order:
        n_t = int((ordered["tier"] == t).sum())
        if n_t == 0:
            continue
        if y_cursor > 0:
            ax.axhline(y_cursor - 0.5, color="white", linewidth=2.5)
        mid_frac = 1.0 - (y_cursor + n_t / 2) / n_rows
        ax.annotate(t, xy=(1.0, mid_frac), xycoords="axes fraction",
                    xytext=(6, 0), textcoords="offset points",
                    fontsize=8, va="center", fontstyle="italic",
                    color=tier_colors[t])
        y_cursor += n_t

    ax.set_title("Pathway Prominence: Δμ per cancer (significant only)", fontsize=12, pad=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "prominence_heatmap.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "prominence_heatmap.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {OUT_DIR / 'prominence_heatmap.png'}")


# ── Plot 2: Functional metacluster bubble plot ────────────────────────────────

def plot_functional_bubbles(summary: pd.DataFrame) -> None:
    """
    Bubble plot: X = n_sig_cancers, Y = max Δμ.
    Bubble size ∝ pathway gene count (from KEGG metadata; fixed if unavailable).
    Bubble color = high-level functional category.
    """
    df = summary.dropna(subset=["max_delta"]).copy()
    n_genes_map = _load_n_genes()

    df["category"] = df["pathway_name"].apply(_assign_category)
    df["n_genes"]  = df.index.map(lambda p: n_genes_map.get(p, 0))
    # Fall back to median gene count if metadata unavailable
    median_ng = df["n_genes"].replace(0, np.nan).median()
    df["n_genes"] = df["n_genes"].replace(0, median_ng if pd.notna(median_ng) else 100)

    # Bubble area proportional to n_genes
    size_scale = 1200 / df["n_genes"].max()
    sizes = (df["n_genes"] * size_scale).clip(lower=20)

    categories = df["category"].unique()
    fig, ax = plt.subplots(figsize=(10, 7))

    for cat in sorted(categories):
        sub = df[df["category"] == cat]
        ax.scatter(
            sub["n_sig_cancers"], sub["max_delta"],
            s=sizes[sub.index], color=_CAT_PALETTE.get(cat, "#888888"),
            alpha=0.75, linewidths=0.5, edgecolors="#444444",
            label=cat, zorder=3,
        )

    ax.set_xlabel("Number of significant cancer types  (FDR(p-value) < 0.05)",
                  fontsize=FS_LABEL, labelpad=8)
    ax.set_ylabel(r"Max $\Delta\mu$  (significant cancers)",
                  fontsize=FS_LABEL, labelpad=8)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.tick_params(labelsize=FS_TICK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(linestyle=":", alpha=0.3, zorder=0)

    legend = ax.legend(title="Functional category", fontsize=9,
                       title_fontsize=9, framealpha=0.85,
                       loc="upper left", ncol=2)

    # Size legend (3 representative gene-count values)
    for ng, label in [(50, "50 genes"), (200, "200 genes"), (500, "500 genes")]:
        ax.scatter([], [], s=ng * size_scale, color="#aaaaaa",
                   edgecolors="#444444", linewidths=0.5, label=label)
    ax.legend(handles=ax.get_legend_handles_labels()[0][-3:],
              title="Pathway size", fontsize=9, title_fontsize=9,
              loc="lower right", framealpha=0.85)
    ax.add_artist(legend)

    ax.set_title("Pathway Functional Metaclusters", fontsize=13, pad=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "functional_bubbles.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "functional_bubbles.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {OUT_DIR / 'functional_bubbles.png'}")


# ── Plot 3: Signal Decay Profile ──────────────────────────────────────────────

def plot_signal_decay(summary: pd.DataFrame, all_df: pd.DataFrame) -> None:
    """
    Rank-abundance curves for the top 5 recurrent and top 5 specific pathways.
    X = cancer rank by Δμ (1st, 2nd, …), Y = Δμ.
    Recurrent pathways → flat curves; specific pathways → sharp cliff.
    """
    df = summary.dropna(subset=["max_delta"]).copy()
    x_mid = np.median(df["n_sig_cancers"].values)

    recurrent = df[df["n_sig_cancers"] > x_mid].nlargest(5, "n_sig_cancers")
    specific  = df[df["n_sig_cancers"] <= x_mid].nlargest(5, "max_delta")

    sig_df = all_df[all_df["q_value"] < Q_THRESH][["pathway", "cancer", "delta_means"]]

    rec_cmap  = plt.cm.Reds
    spec_cmap = plt.cm.Blues

    fig, ax = plt.subplots(figsize=(9, 6))

    for i, (pid, row) in enumerate(recurrent.iterrows()):
        vals = sig_df[sig_df["pathway"] == pid]["delta_means"].sort_values(ascending=False).values
        ranks = np.arange(1, len(vals) + 1)
        color = rec_cmap(0.4 + 0.5 * i / max(len(recurrent) - 1, 1))
        name  = row["pathway_name"][:35]
        ax.plot(ranks, vals, color=color, linewidth=1.8, marker="o", markersize=4,
                label=f"{name}  (n={len(vals)})", zorder=3)

    for i, (pid, row) in enumerate(specific.iterrows()):
        vals = sig_df[sig_df["pathway"] == pid]["delta_means"].sort_values(ascending=False).values
        ranks = np.arange(1, len(vals) + 1)
        color = spec_cmap(0.4 + 0.5 * i / max(len(specific) - 1, 1))
        name  = row["pathway_name"][:35]
        ax.plot(ranks, vals, color=color, linewidth=1.8, marker="s", markersize=4,
                linestyle="--", label=f"{name}  (n={len(vals)})", zorder=3)

    ax.set_xlabel("Cancer rank by Δμ  (1st = strongest)", fontsize=FS_LABEL, labelpad=8)
    ax.set_ylabel(r"$\Delta\mu$", fontsize=FS_LABEL, labelpad=8)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.tick_params(labelsize=FS_TICK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(linestyle=":", alpha=0.3, zorder=0)

    # Two-section legend
    from matplotlib.lines import Line2D
    rec_patch  = Line2D([0], [0], color="salmon",     lw=2, marker="o", ms=5, label="● Recurrent (top 5)")
    spec_patch = Line2D([0], [0], color="steelblue",  lw=2, marker="s", ms=5, ls="--", label="■ Specific (top 5)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=[rec_patch, spec_patch] + handles,
              labels=["● Recurrent (top 5)", "■ Specific (top 5)"] + labels,
              fontsize=8, ncol=2, framealpha=0.85, loc="upper right")

    ax.set_title("Signal Decay Profile: Recurrent vs. Specific Pathways", fontsize=13, pad=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "signal_decay.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "signal_decay.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {OUT_DIR / 'signal_decay.png'}")


# ── Plot 4: Bipartite Network ─────────────────────────────────────────────────

def plot_bipartite_network(summary: pd.DataFrame, all_df: pd.DataFrame) -> None:
    """
    Bipartite network: cancer nodes (left) ↔ pathway nodes (right).
    Edge exists where q < Q_THRESH; thickness and alpha scale with Δμ.
    Hub pathways (many edges) vs. satellite pathways (few edges) are visually clear.
    """
    # Select top 18 pathways by n_sig_cancers then max_delta
    top_pathways = (
        summary.dropna(subset=["max_delta"])
        .sort_values(["n_sig_cancers", "max_delta"], ascending=[False, False])
        .head(18)
    )
    pathway_ids   = top_pathways.index.tolist()
    pathway_names = top_pathways["pathway_name"].str[:40].tolist()

    sig_edges = (
        all_df[
            (all_df["q_value"] < Q_THRESH) &
            (all_df["pathway"].isin(pathway_ids)) &
            (all_df["delta_means"] > 0)
        ][["cancer", "pathway", "delta_means"]]
        .dropna()
    )
    cancers = sorted(sig_edges["cancer"].unique())

    n_c = len(cancers)
    n_p = len(pathway_ids)
    if n_c == 0 or n_p == 0:
        return

    fig, ax = plt.subplots(figsize=(12, max(8, max(n_c, n_p) * 0.45)))
    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(-0.5, max(n_c, n_p) - 0.5)
    ax.axis("off")

    c_y = {c: i * (n_p - 1) / max(n_c - 1, 1) for i, c in enumerate(cancers)}
    p_y = {p: i for i, p in enumerate(pathway_ids)}

    # Draw edges
    delta_max = sig_edges["delta_means"].max()
    for _, row in sig_edges.iterrows():
        lw    = 0.3 + 2.5 * row["delta_means"] / delta_max
        alpha = 0.15 + 0.65 * row["delta_means"] / delta_max
        ax.plot([0, 1], [c_y[row["cancer"]], p_y[row["pathway"]]],
                color=PATHOGENIC_COLOR, linewidth=lw, alpha=alpha, zorder=1)

    # Cancer nodes (left)
    for c, y in c_y.items():
        ax.scatter(0, y, s=120, color=COLOR_MAP.get("teal", "#2AAFB5"),
                   edgecolors="#333333", linewidths=0.6, zorder=3)
        ax.text(-0.03, y, c, ha="right", va="center", fontsize=8)

    # Pathway nodes (right)
    for pid, y in p_y.items():
        idx   = pathway_ids.index(pid)
        name  = pathway_names[idx]
        n_sig = int((sig_edges["pathway"] == pid).sum())
        ax.scatter(1, y, s=60 + 15 * n_sig,
                   color=PATHOGENIC_COLOR, edgecolors="#333333",
                   linewidths=0.6, zorder=3)
        ax.text(1.03, y, name, ha="left", va="center", fontsize=8)

    ax.text(-0.15, n_p - 0.1, "Cancer types", ha="center", va="bottom",
            fontsize=10, fontweight="bold")
    ax.text(1.15,  n_p - 0.1, "Pathways",     ha="center", va="bottom",
            fontsize=10, fontweight="bold")
    ax.set_title(
        f"Bipartite Network: cancer–pathway associations  (FDR(p-value) < {Q_THRESH}, Δμ > 0)\n"
        f"Edge width ∝ Δμ",
        fontsize=12, pad=12,
    )

    fig.tight_layout()
    fig.savefig(OUT_DIR / "bipartite_network.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "bipartite_network.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {OUT_DIR / 'bipartite_network.png'}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data…")
    all_df = load_data()
    n_cancers_total = all_df["cancer"].nunique()
    print(f"  {len(all_df):,} rows across {n_cancers_total} cancer types")

    print("Building summary…")
    summary = build_summary(all_df)
    print(f"  {len(summary)} pathways with ≥1 significant cancer type")

    print("Plotting specificity_delta.png…")
    _make_fig(
        summary,
        y_col="max_delta",
        y_label=r"Max $\Delta\mu$  (across significant cancers)",
        out_name="specificity_delta_yl.png",
        n_cancers_total=n_cancers_total,
        show_labels=True,
        type=TYPE_DELTA,
    )
    _make_fig(
        summary,
        y_col="max_delta",
        y_label=r"Max $\Delta\mu$  (across significant cancers)",
        out_name="specificity_delta_nl.png",
        n_cancers_total=n_cancers_total,
        show_labels=False,
        type=TYPE_DELTA,
    )

    print("Plotting specificity_neglogq.png…")
    _make_fig(
        summary,
        y_col="max_neg_logq",
        y_label=r"Max $-\log_{10}$(FDR(p-value))  (across all cancers)",
        out_name="specificity_neglogq_yl.png",
        n_cancers_total=n_cancers_total,
        show_labels=True,
        type=TYPE_NEGLOGQ,
    )
    _make_fig(
        summary,
        y_col="max_neg_logq",
        y_label=r"Max $-\log_{10}$(FDR(p-value))  (across all cancers)",
        out_name="specificity_neglogq_nl.png",
        n_cancers_total=n_cancers_total,
        show_labels=False,
        type=TYPE_NEGLOGQ,
    )

    print("Plotting specificity zoom (0–30 %) variants…")
    _make_fig(
        summary, y_col="max_delta",
        y_label=r"Max $\Delta\mu$  (across significant cancers)",
        out_name="specificity_delta_yl_zoom30.png",
        n_cancers_total=n_cancers_total, show_labels=True,
        type=TYPE_DELTA, xlim=(0, 0.30),
    )
    _make_fig(
        summary, y_col="max_delta",
        y_label=r"Max $\Delta\mu$  (across significant cancers)",
        out_name="specificity_delta_nl_zoom30.png",
        n_cancers_total=n_cancers_total, show_labels=False,
        type=TYPE_DELTA, xlim=(0, 0.30),
    )
    _make_fig(
        summary, y_col="max_neg_logq",
        y_label=r"Max $-\log_{10}$(FDR(p-value))  (across all cancers)",
        out_name="specificity_neglogq_yl_zoom30.png",
        n_cancers_total=n_cancers_total, show_labels=True,
        type=TYPE_NEGLOGQ, xlim=(0, 0.30),
    )
    _make_fig(
        summary, y_col="max_neg_logq",
        y_label=r"Max $-\log_{10}$(FDR(p-value))  (across all cancers)",
        out_name="specificity_neglogq_nl_zoom30.png",
        n_cancers_total=n_cancers_total, show_labels=False,
        type=TYPE_NEGLOGQ, xlim=(0, 0.30),
    )

    _make_fig(
        summary, y_col="max_delta",
        y_label=r"Max $\Delta\mu$  (across significant cancers)",
        out_name="specificity_delta_nl_zoom30_xy.png",
        n_cancers_total=n_cancers_total, show_labels=True,
        type=TYPE_DELTA, xlim=(0, 0.30), ylim=(0, 0.30), n_top_labels=10,
    )

    print("Plotting labeled_pathways_bar.png…")
    plot_labeled_bar(summary, n_cancers_total)

    print("Plotting prominence_heatmap.png…")
    plot_prominence_heatmap(summary, all_df, n_cancers_total)

    print("Plotting functional_bubbles.png…")
    plot_functional_bubbles(summary)

    print("Plotting signal_decay.png…")
    plot_signal_decay(summary, all_df)

    print("Plotting bipartite_network.png…")
    plot_bipartite_network(summary, all_df)

    print("Done.")


if __name__ == "__main__":
    main()
