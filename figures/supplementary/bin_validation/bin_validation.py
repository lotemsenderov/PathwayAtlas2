"""
Bin-count sensitivity validation figures.

  1. corr_heatmap.png   — Pearson R heatmap across all bin-count pairs
  2. concordance.png    — Bubble concordance: q-values at each bin count vs reference
  3. discovery.png      — Grouped bar: significant pathways at q<0.05 and q<0.01
"""
from pathlib import Path
import sys
import warnings
import glob
import os
import re

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy.stats import pearsonr

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import (
    RESULTS_DISTANCES_P, RESULTS_P, FIGURES_P,
    COLOR_MAP, set_paper_palette,
)

set_paper_palette()

OUT_DIR  = Path(FIGURES_P) / "supplementary" / "bin_validation"

# ── Typography ────────────────────────────────────────────────────────────────
FS_LABEL  = 16
FS_TICK   = 14
FS_LEGEND = 12
FS_ANNOT  = 13

REF_BINS  = 100   # reference bin count for the concordance figure


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_filtered_pathways() -> set:
    """Pathway IDs that survived the main analysis filter (RESULTS_DISTANCES_P)."""
    pathways = set()
    for f in glob.glob(os.path.join(RESULTS_DISTANCES_P, "*.csv")):
        try:
            df = pd.read_csv(f)
            if not df.empty:
                pathways.update(df["pathway"].dropna().unique())
        except Exception:
            continue
    return pathways


def _load_bin_data(results_dir: str, keep_pathways: set) -> pd.DataFrame:
    """
    Load all pan_cancer_bins_*.csv files.
    Keep only hsa pathways that passed the main analysis filter.
    """
    all_files = glob.glob(os.path.join(results_dir, "pan_cancer_bins_*.csv"))
    if not all_files:
        print(f"No files found in {results_dir}")
        return pd.DataFrame()

    dfs = []
    for f in all_files:
        df = pd.read_csv(f)
        if "bins" not in df.columns:
            match = re.search(r"bins_(\d+)", f)
            if match:
                df["bins"] = int(match.group(1))
        df["bins"] = df["bins"].astype(int)
        dfs.append(df)

    full_df = pd.concat(dfs, ignore_index=True)
    full_df = full_df[full_df["pathway"].str.startswith("hsa")].copy()
    full_df = full_df[full_df["pathway"].isin(keep_pathways)].copy()

    print(f"  → {full_df['pathway'].nunique()} hsa pathways after filtering")
    return full_df


def _make_q_pivot(full_df: pd.DataFrame) -> pd.DataFrame:
    """Pivot to pathway × bin_count matrix of q-values, sorted by bin count."""
    bins_order = sorted(full_df["bins"].unique())
    return (
        full_df.pivot(index="pathway", columns="bins", values="q_value")
        .reindex(bins_order, axis=1)
    )


def _log_q(q_pivot: pd.DataFrame) -> pd.DataFrame:
    """−log₁₀(q + ε) transform applied to every column."""
    return -np.log10(q_pivot + 1e-4)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 – Pairwise correlation heatmap
# ─────────────────────────────────────────────────────────────────────────────

def _fig_correlation_heatmap(q_pivot: pd.DataFrame, save_path: str) -> None:
    lq   = _log_q(q_pivot)
    bins = list(lq.columns)
    n    = len(bins)

    corr = np.full((n, n), np.nan)
    for i, b1 in enumerate(bins):
        for j, b2 in enumerate(bins):
            mask = lq[b1].notna() & lq[b2].notna()
            r, _ = pearsonr(lq[b1][mask], lq[b2][mask])
            corr[i, j] = r

    corr_df    = pd.DataFrame(corr, index=bins, columns=bins)
    mask_upper = np.triu(np.ones((n, n), dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        corr_df,
        mask=mask_upper,
        annot=True,
        fmt=".3f",
        annot_kws={"size": FS_ANNOT},
        cmap="YlOrRd",
        vmin=0.9, vmax=1.0,
        linewidths=0.5,
        linecolor="white",
        square=True,
        ax=ax,
        cbar_kws={"shrink": 0.75},
    )

    ax.set_xlabel("Number of Bins", fontsize=FS_LABEL, labelpad=8)
    ax.set_ylabel("Number of Bins", fontsize=FS_LABEL, labelpad=8)
    ax.tick_params(axis="both", labelsize=FS_TICK)

    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=FS_TICK - 1)
    cbar.set_label("Pearson R  (−log₁₀ q)", fontsize=FS_LABEL - 2)
    cbar.set_ticks([0.90, 0.92, 0.94, 0.96, 0.98, 1.00])

    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 – Concordance bubble plot
# ─────────────────────────────────────────────────────────────────────────────

def _fig_concordance(q_pivot: pd.DataFrame, save_path: str) -> None:
    """
    Bubble-grid concordance: x = −log₁₀(q) at the reference bin count,
    y = −log₁₀(q) at every other bin count, color-coded per bin count.

    Bubbles are drawn largest-first so smaller (rarer) bubbles sit on top
    with higher alpha, preventing large dense regions from drowning detail.
    """
    if REF_BINS not in q_pivot.columns:
        print(f"Reference bin count {REF_BINS} not in data — skipping concordance figure.")
        return

    lq         = _log_q(q_pivot)
    ref        = lq[REF_BINS]
    other_bins = [b for b in lq.columns if b != REF_BINS]
    colors     = sns.color_palette("Set2", len(other_bins))

    all_concat = pd.concat([ref] + [lq[b] for b in other_bins]).dropna()
    lo, hi     = all_concat.min() - 0.1, all_concat.max() * 1.05

    N_GRID     = 12
    MAX_BUBBLE = 1000
    edges      = np.linspace(lo, hi, N_GRID + 1)
    centers    = 0.5 * (edges[:-1] + edges[1:])

    r_vals      = {}
    all_bubbles = []   # (x_c, y_c, frac, color)  — frac already per-series normalised

    for color, b in zip(colors, other_bins):
        cur  = lq[b]
        mask = ref.notna() & cur.notna()
        r, _ = pearsonr(ref[mask], cur[mask])
        r_vals[b] = r

        H, _, _ = np.histogram2d(ref[mask].values, cur[mask].values,
                                 bins=[edges, edges])
        series_max = H.max() if H.max() > 0 else 1

        xi, yj = np.where(H > 0)
        for i, j in zip(xi, yj):
            frac = np.log1p(H[i, j]) / np.log1p(series_max)   # log-normalised within this series
            all_bubbles.append((centers[i], centers[j], frac, color))

    # Largest first → smallest drawn last = on top with higher alpha
    all_bubbles.sort(key=lambda t: t[2], reverse=True)

    fig, ax = plt.subplots(figsize=(7, 6))

    for x_c, y_c, frac, color in all_bubbles:
        size  = frac * MAX_BUBBLE
        alpha = 0.35 + 0.60 * (1.0 - frac)
        ax.scatter(x_c, y_c, s=size, color=color, alpha=alpha, linewidths=0)

    ax.plot([lo, hi], [lo, hi], "--", color="#666666", linewidth=1.3, zorder=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(f"$-\\log_{{10}}$ Q  ({REF_BINS} bins)", fontsize=FS_LABEL)
    ax.set_ylabel(f"$-\\log_{{10}}$ Q  (other bin counts)", fontsize=FS_LABEL)
    ax.tick_params(axis="both", labelsize=FS_TICK)

    from matplotlib.patches import Patch
    series_handles = [
        Patch(facecolor=color, alpha=0.75, label=f"{b} bins  (R = {r_vals[b]:.3f})")
        for color, b in zip(colors, other_bins)
    ]
    line_handle = plt.Line2D([0], [0], color="#666666", linestyle="--",
                             linewidth=1.3, label="y = x")
    size_handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor="#888888", alpha=0.72,
                   markersize=np.sqrt(f * MAX_BUBBLE) * 0.55,
                   label=f"{int(f * 100)}%")
        for f in [0.02, 0.05, 0.10, 0.25]
    ]

    leg1 = ax.legend(handles=series_handles + [line_handle],
                     fontsize=FS_LEGEND, frameon=True, framealpha=0.88,
                     edgecolor="#cccccc", loc="upper left")
    ax.add_artist(leg1)
    ax.legend(handles=size_handles, title="Rel. density",
              fontsize=FS_LEGEND - 1, title_fontsize=FS_LEGEND - 1,
              frameon=True, framealpha=0.85, edgecolor="#cccccc",
              loc="lower right", handlelength=1.2, borderpad=0.7)

    sns.despine()
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 – Discovery sensitivity bar chart
# ─────────────────────────────────────────────────────────────────────────────

def _fig_discovery(q_pivot: pd.DataFrame, save_path: str) -> None:
    sig_05 = (q_pivot < 0.05).sum()
    sig_01 = (q_pivot < 0.01).sum()

    x_indices = np.arange(len(sig_05))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.bar(x_indices - width / 2, sig_05, width,
           label="q < 0.05", color=COLOR_MAP["light-blue"],
           edgecolor="white", linewidth=0.5)
    ax.bar(x_indices + width / 2, sig_01, width,
           label="q < 0.01", color=COLOR_MAP["significant"],
           edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Number of Bins", fontsize=FS_LABEL)
    ax.set_ylabel("Significant Pathways", fontsize=FS_LABEL)
    ax.set_xticks(x_indices)
    ax.set_xticklabels(sig_05.index, fontsize=FS_TICK)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.legend(loc="upper left", frameon=False, fontsize=FS_LEGEND)
    ax.set_ylim(0, max(sig_05.max(), sig_01.max()) * 1.15)

    for i, v in enumerate(sig_05):
        ax.text(i - width / 2, v + 0.5, str(v),
                ha="center", va="bottom", fontsize=FS_ANNOT, fontweight="bold")
    for i, v in enumerate(sig_01):
        ax.text(i + width / 2, v + 0.5, str(v),
                ha="center", va="bottom", fontsize=FS_ANNOT)

    sns.despine()
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def plot_bin_validation(results_dir: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading filtered pathway set…")
    keep_pathways = _load_filtered_pathways()
    print(f"  → {len(keep_pathways)} pathways in filtered distances results")

    print("Loading bin validation data…")
    full_df = _load_bin_data(results_dir, keep_pathways)
    if full_df.empty:
        return

    q_pivot = _make_q_pivot(full_df)

    print("Rendering figures…")
    _fig_correlation_heatmap(q_pivot, str(OUT_DIR / "corr_heatmap.png"))
    _fig_concordance         (q_pivot, str(OUT_DIR / "concordance.png"))
    _fig_discovery           (q_pivot, str(OUT_DIR / "discovery.png"))
    print("Done.")


if __name__ == "__main__":
    plot_bin_validation(str(Path(RESULTS_P) / "p7_bin_validation_analysis"))













# from plot_boot import *
# boot_plot_folder()

# import warnings
# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import matplotlib.ticker as ticker
# import seaborn as sns
# import glob
# import os
# import re
# from scipy.stats import pearsonr
# from definitions import *

# # ── Typography ────────────────────────────────────────────────────────────────
# FS_LABEL  = 16
# FS_TICK   = 14
# FS_LEGEND = 12
# FS_ANNOT  = 13

# REF_BINS  = 100   # reference bin count used in Option C


# # ─────────────────────────────────────────────────────────────────────────────
# # Data loading
# # ─────────────────────────────────────────────────────────────────────────────

# def _load_filtered_pathways() -> set:
#     """Pathway IDs that survived the main analysis filter (RESULTS_DISTANCES_P)."""
#     pathways = set()
#     for f in glob.glob(os.path.join(RESULTS_DISTANCES_P, "*.csv")):
#         try:
#             df = pd.read_csv(f)
#             if not df.empty:
#                 pathways.update(df['pathway'].dropna().unique())
#         except Exception:
#             continue
#     return pathways


# def _load_bin_data(results_dir: str, keep_pathways: set) -> pd.DataFrame:
#     """
#     Load all pan_cancer_bins_*.csv files.
#     Keep only hsa pathways that passed the main analysis filter.
#     """
#     all_files = glob.glob(os.path.join(results_dir, "pan_cancer_bins_*.csv"))
#     if not all_files:
#         print(f"No files found in {results_dir}")
#         return pd.DataFrame()

#     dfs = []
#     for f in all_files:
#         df = pd.read_csv(f)
#         if 'bins' not in df.columns:
#             match = re.search(r'bins_(\d+)', f)
#             if match:
#                 df['bins'] = int(match.group(1))
#         df['bins'] = df['bins'].astype(int)
#         dfs.append(df)

#     full_df = pd.concat(dfs, ignore_index=True)
#     full_df = full_df[full_df['pathway'].str.startswith('hsa')].copy()
#     full_df = full_df[full_df['pathway'].isin(keep_pathways)].copy()

#     print(f"  → {full_df['pathway'].nunique()} hsa pathways after filtering")
#     return full_df


# def _make_q_pivot(full_df: pd.DataFrame) -> pd.DataFrame:
#     """Pivot to pathway × bin_count matrix of q-values, sorted by bin count."""
#     bins_order = sorted(full_df['bins'].unique())
#     return (full_df
#             .pivot(index='pathway', columns='bins', values='q_value')
#             .reindex(bins_order, axis=1))


# def _log_q(q_pivot: pd.DataFrame) -> pd.DataFrame:
#     """−log₁₀(q + ε) transform applied to every column."""
#     return -np.log10(q_pivot + 1e-4)


# # ─────────────────────────────────────────────────────────────────────────────
# # Option A – Pairwise correlation heatmap  (all bin-count pairs)
# # ─────────────────────────────────────────────────────────────────────────────

# def _fig_correlation_heatmap(q_pivot: pd.DataFrame, save_path: str) -> None:
#     """
#     5×5 lower-triangular heatmap of Pearson R between every pair of bin counts.
#     Computed on −log₁₀(q) so that near-zero q-values are spread out.
#     High values everywhere = the metric is stable regardless of bin choice.
#     """
#     lq = _log_q(q_pivot)
#     bins = list(lq.columns)
#     n    = len(bins)

#     # Build correlation matrix
#     corr = np.full((n, n), np.nan)
#     for i, b1 in enumerate(bins):
#         for j, b2 in enumerate(bins):
#             mask = lq[b1].notna() & lq[b2].notna()
#             r, _ = pearsonr(lq[b1][mask], lq[b2][mask])
#             corr[i, j] = r

#     corr_df = pd.DataFrame(corr, index=bins, columns=bins)

#     # Mask the upper triangle (keep diagonal + lower)
#     mask_upper = np.triu(np.ones((n, n), dtype=bool), k=1)

#     fig, ax = plt.subplots(figsize=(6.5, 5.5))

#     sns.heatmap(
#         corr_df,
#         mask=mask_upper,
#         annot=True,
#         fmt='.3f',
#         annot_kws={'size': FS_ANNOT},
#         cmap='YlOrRd',
#         vmin=0.9, vmax=1.0,          # fixed gradient: 0.9 → 1.0
#         linewidths=0.5,
#         linecolor='white',
#         square=True,
#         ax=ax,
#         cbar_kws={'shrink': 0.75},
#     )

#     ax.set_xlabel("Number of Bins", fontsize=FS_LABEL, labelpad=8)
#     ax.set_ylabel("Number of Bins", fontsize=FS_LABEL, labelpad=8)
#     ax.tick_params(axis='both', labelsize=FS_TICK)

#     cbar = ax.collections[0].colorbar
#     cbar.ax.tick_params(labelsize=FS_TICK - 1)
#     cbar.set_label('Pearson R  (−log₁₀ q)', fontsize=FS_LABEL - 2)
#     # Mark the gradient ends explicitly so readers know the scale is tight
#     cbar.set_ticks([0.90, 0.92, 0.94, 0.96, 0.98, 1.00])

#     # ── Inline annotations in the empty upper-right triangle ────────────────
#     note_kw = dict(transform=ax.transAxes, va='top', ha='left',
#                    fontsize=FS_ANNOT - 1, color='#444444',
#                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.0))

#     fig.tight_layout()
#     fig.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close(fig)
#     print(f"  → {save_path}")


# # ─────────────────────────────────────────────────────────────────────────────
# # Option C – Concordance overlay  (all bin counts vs reference on one scatter)
# # ─────────────────────────────────────────────────────────────────────────────

# def _fig_concordance(q_pivot: pd.DataFrame, save_path: str) -> None:
#     """
#     Bubble-grid concordance: x = −log₁₀(q) at the reference bin count (100),
#     y = −log₁₀(q) at every other bin count, color-coded per bin count.

#     Each grid cell is a bubble whose area encodes local density.
#     Bubbles are drawn largest-first so smaller (rarer) bubbles sit on top
#     with higher alpha, preventing large dense regions from drowning detail.
#     """
#     if REF_BINS not in q_pivot.columns:
#         print(f"Reference bin count {REF_BINS} not in data — skipping concordance figure.")
#         return

#     lq         = _log_q(q_pivot)
#     ref        = lq[REF_BINS]
#     other_bins = [b for b in lq.columns if b != REF_BINS]
#     colors     = sns.color_palette("Set2", len(other_bins))

#     # Determine axis range up front (needed for consistent bins across series)
#     all_concat = pd.concat([ref] + [lq[b] for b in other_bins]).dropna()
#     lo, hi     = all_concat.min() - 0.1, all_concat.max() * 1.05

#     # Bubble-grid settings
#     N_GRID     = 12
#     MAX_BUBBLE = 420
#     edges      = np.linspace(lo, hi, N_GRID + 1)
#     centers    = 0.5 * (edges[:-1] + edges[1:])

#     # Build all bubbles and collect Pearson R per series
#     r_vals      = {}
#     all_bubbles = []   # (x_c, y_c, count, color)
#     global_max  = 1

#     for color, b in zip(colors, other_bins):
#         cur  = lq[b]
#         mask = ref.notna() & cur.notna()
#         r, _ = pearsonr(ref[mask], cur[mask])
#         r_vals[b] = r

#         H, _, _ = np.histogram2d(ref[mask].values, cur[mask].values,
#                                  bins=[edges, edges])
#         global_max = max(global_max, H.max())

#         xi, yj   = np.where(H > 0)
#         for i, j in zip(xi, yj):
#             all_bubbles.append((centers[i], centers[j], int(H[i, j]), color))

#     # Sort largest → smallest so small bubbles are drawn last (on top)
#     all_bubbles.sort(key=lambda t: t[2], reverse=True)

#     fig, ax = plt.subplots(figsize=(7, 6))

#     for x_c, y_c, count, color in all_bubbles:
#         frac  = count / global_max
#         size  = frac * MAX_BUBBLE
#         alpha = 0.35 + 0.60 * (1.0 - frac)   # smaller → more opaque
#         ax.scatter(x_c, y_c, s=size, color=color, alpha=alpha, linewidths=0)

#     # Identity line
#     ax.plot([lo, hi], [lo, hi], '--', color='#666666', linewidth=1.3, zorder=0)

#     ax.set_xlim(lo, hi)
#     ax.set_ylim(lo, hi)
#     ax.set_xlabel(f"$-\\log_{{10}}$ Q  ({REF_BINS} bins)", fontsize=FS_LABEL)
#     ax.set_ylabel(f"$-\\log_{{10}}$ Q  (other bin counts)", fontsize=FS_LABEL)
#     ax.tick_params(axis='both', labelsize=FS_TICK)

#     # Legend: one patch per bin-count series + identity line
#     from matplotlib.patches import Patch
#     series_handles = [
#         Patch(facecolor=color, alpha=0.75, label=f'{b} bins  (R = {r_vals[b]:.3f})')
#         for color, b in zip(colors, other_bins)
#     ]
#     line_handle = plt.Line2D([0], [0], color='#666666', linestyle='--',
#                               linewidth=1.3, label='y = x')

#     # Bubble-size reference legend (relative density)
#     size_handles = [
#         plt.Line2D([0], [0], marker='o', color='w',
#                    markerfacecolor='#888888', alpha=0.72,
#                    markersize=np.sqrt(f * MAX_BUBBLE) * 0.55,
#                    label=f'{int(f * 100)}%')
#         for f in [0.02, 0.05, 0.10, 0.25]
#     ]

#     leg1 = ax.legend(handles=series_handles + [line_handle],
#                      fontsize=FS_LEGEND, frameon=True, framealpha=0.88,
#                      edgecolor='#cccccc', loc='upper left')
#     ax.add_artist(leg1)
#     ax.legend(handles=size_handles, title='Rel. density',
#               fontsize=FS_LEGEND - 1, title_fontsize=FS_LEGEND - 1,
#               frameon=True, framealpha=0.85, edgecolor='#cccccc',
#               loc='lower right', handlelength=1.2, borderpad=0.7)

#     sns.despine()
#     fig.tight_layout()
#     fig.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close(fig)
#     print(f"  → {save_path}")


# # ─────────────────────────────────────────────────────────────────────────────
# # Discovery sensitivity – grouped bar (q < 0.05 and q < 0.01 per bin count)
# # ─────────────────────────────────────────────────────────────────────────────

# def _fig_discovery(q_pivot: pd.DataFrame, save_path: str) -> None:
#     sig_05 = (q_pivot < 0.05).sum()
#     sig_01 = (q_pivot < 0.01).sum()

#     x_indices = np.arange(len(sig_05))
#     width = 0.35

#     fig, ax = plt.subplots(figsize=(9, 6))

#     ax.bar(x_indices - width / 2, sig_05, width,
#            label='q < 0.05', color=COLOR_MAP['light-blue'],
#            edgecolor='white', linewidth=0.5)
#     ax.bar(x_indices + width / 2, sig_01, width,
#            label='q < 0.01', color=COLOR_MAP['significant'],
#            edgecolor='white', linewidth=0.5)

#     ax.set_xlabel("Number of Bins", fontsize=FS_LABEL)
#     ax.set_ylabel("Significant Pathways", fontsize=FS_LABEL)
#     ax.set_xticks(x_indices)
#     ax.set_xticklabels(sig_05.index, fontsize=FS_TICK)
#     ax.tick_params(axis='y', labelsize=FS_TICK)
#     ax.legend(loc='upper left', frameon=False, fontsize=FS_LEGEND)
#     ax.set_ylim(0, max(sig_05.max(), sig_01.max()) * 1.15)

#     for i, v in enumerate(sig_05):
#         ax.text(i - width / 2, v + 0.5, str(v),
#                 ha='center', va='bottom', fontsize=FS_ANNOT, fontweight='bold')
#     for i, v in enumerate(sig_01):
#         ax.text(i + width / 2, v + 0.5, str(v),
#                 ha='center', va='bottom', fontsize=FS_ANNOT)

#     sns.despine()
#     fig.tight_layout()
#     fig.savefig(save_path, dpi=300, bbox_inches='tight')
#     plt.close(fig)
#     print(f"  → {save_path}")


# # ─────────────────────────────────────────────────────────────────────────────
# # Entry point
# # ─────────────────────────────────────────────────────────────────────────────

# def plot_bin_validation(results_dir: str) -> None:
#     print("Loading filtered pathway set…")
#     keep_pathways = _load_filtered_pathways()
#     print(f"  → {len(keep_pathways)} pathways in filtered distances results")

#     print("Loading bin validation data…")
#     full_df = _load_bin_data(results_dir, keep_pathways)
#     if full_df.empty:
#         return

#     q_pivot = _make_q_pivot(full_df)

#     print("Rendering figures…")
#     _fig_correlation_heatmap(q_pivot, pjoin(PLOTS_P, "p7_bin_validation_corr_heatmap.png"))
#     _fig_concordance         (q_pivot, pjoin(PLOTS_P, "p7_bin_validation_concordance.png"))
#     _fig_discovery           (q_pivot, pjoin(PLOTS_P, "p7_bin_validation_discovery.png"))
#     print("Done.")


# if __name__ == "__main__":
#     plot_bin_validation(pjoin(RESULTS_P, "p7_bin_validation_analysis"))
