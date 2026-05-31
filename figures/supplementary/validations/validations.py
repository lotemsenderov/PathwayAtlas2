"""
Validation figures: show that the enrichment q-value is independent of
  (A) mutation density,
  (B) pathway coverage ratio, and
  (C) pathway size (number of genes).

Design choices:
  - Y-axis: log scale (q values span 0.001–1, i.e. ~3 decades).
  - "No correlation" is shown via **binned medians + IQR shading**:
      flat line → distribution of q-values does not shift with x.
  - A dashed reference at q = 0.05 marks the significance threshold.
  - Individual panels are also saved separately.
"""
from pathlib import Path
import sys
import os
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.offsetbox import (AnchoredOffsetbox, HPacker, VPacker,
                                   TextArea, DrawingArea)
import seaborn as sns
from scipy import stats

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import RESULTS_DISTANCES_P, FIGURES_P, COLOR_MAP, set_paper_palette

set_paper_palette()

# ── Typography ────────────────────────────────────────────────────────────────
FS_TITLE    = 17
FS_LABEL    = 14
FS_TICK     = 12
FS_ANNOT    = 11
FS_SUPTITLE = 19

# ── Shared style ──────────────────────────────────────────────────────────────
BUBBLE_COLOR = COLOR_MAP['dark-blue']
MEDIAN_COLOR = COLOR_MAP['red']
Q_THRESH     = 0.05    # significance reference line
N_BINS       = 8       # x-bins for the median overlay
N_X_BUBBLES  = 12      # x-bins for bubble grid
N_Y_BUBBLES  = 10      # y-bins for bubble grid (log space)
MAX_BUBBLE   = 480     # pt² of the largest bubble


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame | None:
    """Load and combine all result CSV files from RESULTS_DISTANCES_P."""
    all_files = glob.glob(os.path.join(RESULTS_DISTANCES_P, "*.csv"))
    df_list = []
    for f in all_files:
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if df.empty:
            continue
        df_list.append(df)
    if not df_list:
        print("Error: No valid data found in RESULTS_DISTANCES_P.")
        return None
    return pd.concat(df_list, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _binned_median_overlay(ax: plt.Axes,
                           x: pd.Series, y: pd.Series,
                           log_x: bool = False) -> None:
    """
    Overlay binned median ± IQR on the axis.

    Bins are created in the natural space of x (geometric if log_x=True).
    A **flat** median line is the visual signature of no correlation.
    """
    xv, yv = np.asarray(x), np.asarray(y)

    if log_x:
        edges   = np.geomspace(xv.min(), xv.max(), N_BINS + 1)
        centers = np.sqrt(edges[:-1] * edges[1:])          # geometric midpoints
    else:
        edges   = np.linspace(xv.min(), xv.max(), N_BINS + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])

    labels  = pd.cut(pd.Series(xv), bins=edges, include_lowest=True)
    grouped = pd.Series(yv).groupby(labels, observed=True)

    med = grouped.median()
    q25 = grouped.quantile(0.25)
    q75 = grouped.quantile(0.75)
    cnt = grouped.count()

    # Only plot bins that have ≥ 10 observations
    mask = (cnt >= 10).values
    c = centers[mask]
    if c.size == 0:
        return

    ax.plot(c, med.values[mask],
            'o-', color=MEDIAN_COLOR, linewidth=2.5, markersize=7, zorder=5, alpha=0.8)
    ax.fill_between(c, q25.values[mask], q75.values[mask],
                    alpha=0.22, color=MEDIAN_COLOR, zorder=4)


def _bubble_grid(ax: plt.Axes,
                 x: pd.Series, y: pd.Series,
                 log_x: bool = False) -> None:
    """
    Replace a raw scatter with a 2-D binned bubble chart.
    Bubble area is proportional to the count of data points in that (x, y) cell.
    Y bins are always in log space to match the log-scaled q-value axis.
    """
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)

    # X edges
    if log_x:
        x_edges   = np.geomspace(xv.min(), xv.max(), N_X_BUBBLES + 1)
        x_centers = np.sqrt(x_edges[:-1] * x_edges[1:])
    else:
        x_edges   = np.linspace(xv.min(), xv.max(), N_X_BUBBLES + 1)
        x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])

    # Y edges fixed to the axis range, in log space
    y_edges   = np.geomspace(6e-4, 1.3, N_Y_BUBBLES + 1)
    y_centers = np.sqrt(y_edges[:-1] * y_edges[1:])

    H, _, _ = np.histogram2d(xv, yv, bins=[x_edges, y_edges])
    max_count = H.max() if H.max() > 0 else 1

    xi_grid, yj_grid = np.meshgrid(range(N_X_BUBBLES), range(N_Y_BUBBLES), indexing='ij')
    counts_flat = H[xi_grid.ravel(), yj_grid.ravel()]
    mask = counts_flat > 0

    ax.scatter(
        x_centers[xi_grid.ravel()[mask]],
        y_centers[yj_grid.ravel()[mask]],
        s=(counts_flat[mask] / max_count) * MAX_BUBBLE,
        color=BUBBLE_COLOR,
        alpha=0.72,
        linewidths=0.4,
        edgecolors='white',
        zorder=3,
    )

    # Size legend: reference bubbles labeled as % of max cell density
    from matplotlib.lines import Line2D
    fracs   = [0.02, 0.05, 0.10, 0.25]
    handles = [
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor=BUBBLE_COLOR, alpha=0.72,
               markeredgecolor='white',
               markersize=np.sqrt(f * MAX_BUBBLE) * 0.55,
               label=f'{int(f * 100)}%')
        for f in fracs
    ]
    ax.legend(handles=handles, title='Rel. density', loc='upper right',
              fontsize=FS_ANNOT - 1, title_fontsize=FS_ANNOT - 1,
              frameon=True, framealpha=0.85, edgecolor='#cccccc',
              handlelength=1.2, borderpad=0.7)


def _add_significance_line(ax: plt.Axes) -> None:
    """Dashed grey line at q = 0.05 as a significance reference."""
    ax.axhline(Q_THRESH, linestyle='--', color='#888888',
               linewidth=1.3, alpha=0.75, zorder=3)
    ax.text(
        0.015, Q_THRESH * 1.25, f'q = {Q_THRESH}',
        transform=ax.get_yaxis_transform(),
        fontsize=FS_ANNOT - 1, color='#666666', va='bottom',
    )


def _add_combined_legend(ax: plt.Axes,
                         x: pd.Series, y: pd.Series,
                         loc: str = 'lower left',
                         show_median: bool = True) -> None:
    """
    When show_median=True:  side-by-side box with median/IQR handles + Spearman stats.
    When show_median=False: compact box with Spearman stats only.
    """
    r, p = stats.spearmanr(x, y)
    # Print Spearman stats for visibility
    try:
        n_obs = int(len(x))
    except Exception:
        n_obs = None
    if np.isnan(r) or np.isnan(p):
        print(f"[INFO] Spearman result: r or p is NaN (r={r}, p={p}, n={n_obs})")
    else:
        print(f"[INFO] Spearman r = {r:.4f}, p = {p:.4g}, n = {n_obs}")

    p_str = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    fp = dict(size=FS_ANNOT)

    if not show_median:
        # Stats-only compact box
        box = VPacker(children=[
            TextArea(f'ρ = {r:.2f}', textprops=fp),
            TextArea(p_str,           textprops=fp),
        ], pad=2, sep=4, align='left')
        ab = AnchoredOffsetbox(loc=loc, child=box, pad=0.45,
                               frameon=True, prop=fp, borderpad=0.5)
        ab.patch.set(facecolor='white', edgecolor='#cccccc', alpha=0.88, linewidth=0.8)
        ax.add_artist(ab)
        return

    RH = FS_ANNOT + 3   # row height in points  (~14 pt for FS_ANNOT=11)
    HW = 22             # handle widget width in points

    # ── Left column: visual handles + labels ────────────────────────────
    # Row 1 – line + marker for "Bin median"
    da_line = DrawingArea(HW, RH, 0, 0)
    da_line.add_artist(Line2D([2, HW - 2], [RH / 2, RH / 2],
                               color=MEDIAN_COLOR, lw=2.5, alpha=0.8))
    da_line.add_artist(Line2D([HW / 2], [RH / 2],
                               marker='o', color=MEDIAN_COLOR,
                               ms=6.5, lw=0, markeredgewidth=0, alpha=0.8))

    # Row 2 – filled rectangle for "IQR (25–75%)"
    da_iqr = DrawingArea(HW, RH, 0, 0)
    da_iqr.add_artist(mpatches.Rectangle(
        [2, RH * 0.15], HW - 4, RH * 0.70,
        facecolor=MEDIAN_COLOR, alpha=0.30, edgecolor='none',
    ))

    row1 = HPacker(children=[da_line, TextArea('Bin median',   textprops=fp)],
                   pad=0, sep=4, align='center')
    row2 = HPacker(children=[da_iqr,  TextArea('IQR (25–75%)', textprops=fp)],
                   pad=0, sep=4, align='center')
    left_col = VPacker(children=[row1, row2], pad=0, sep=5, align='left')

    # ── Vertical separator ───────────────────────────────────────────────
    SEP_H = 2 * RH + 5           # total height of the two rows + inner spacing
    sep_da = DrawingArea(12, SEP_H, 0, 0)
    sep_da.add_artist(mpatches.Rectangle(
        [5, 1], 1.5, SEP_H - 2,
        facecolor='#bbbbbb', edgecolor='none',
    ))

    # ── Right column: stats text ─────────────────────────────────────────
    right_col = VPacker(children=[
        TextArea(f'ρ = {r:.2f}', textprops=fp),
        TextArea(p_str,           textprops=fp),
    ], pad=0, sep=5, align='left')

    # ── Assemble and anchor ──────────────────────────────────────────────
    box = HPacker(children=[left_col, sep_da, right_col], pad=4, sep=4, align='center')

    ab = AnchoredOffsetbox(
        loc=loc, child=box, pad=0.45,
        frameon=True, prop=fp, borderpad=0.5,
    )
    ab.patch.set(facecolor='white', edgecolor='#cccccc',
                 alpha=0.88, linewidth=0.8)
    ax.add_artist(ab)


def _style_ax(ax: plt.Axes,
              title: str, xlabel: str, ylabel: str,
              log_x: bool = False) -> None:
    """Apply consistent axis styling with log y scale."""
    #ax.set_title(title, fontsize=FS_TITLE, fontweight='bold', pad=10)
    ax.set_xlabel(xlabel, fontsize=FS_LABEL, labelpad=6)
    ax.set_ylabel(ylabel, fontsize=FS_LABEL, labelpad=6)
    ax.tick_params(axis='both', labelsize=FS_TICK)

    # Log y scale — spread the 3-decade range (0.001 → 1.0)
    ax.set_yscale('log')
    ax.set_ylim(6e-4, 1.3)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))

    if log_x:
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))

    ax.grid(True, linestyle=':', alpha=0.5, which='both')
    ax.spines[['top', 'right']].set_visible(False)


# ─────────────────────────────────────────────────────────────────────────────
# Individual panel functions
# ─────────────────────────────────────────────────────────────────────────────

def _panel_mutation_density(ax: plt.Axes, df: pd.DataFrame, show_median: bool = True) -> None:
    """
    Panel A – Enrichment vs. Mutation Density (AA-normalised).

    X: mutations / total_aa_length  — mutations per residue.
         Normalising by total amino-acid length (not just gene count) removes
         the size bias: ρ vs length drops from 0.34 → 0.03.
    Y: q-value (log)

    Each point = one pathway × one cancer type.
    """
    sub = df[df['total_aa_length'] > 0].copy()
    sub['density'] = sub['num_mutations'] / sub['total_aa_length']
    sub = sub[sub['density'] > 0]

    ax.set_xscale('log')
    _bubble_grid(ax, sub['density'], sub['q_value'], log_x=True)

    if show_median:
        _binned_median_overlay(ax, sub['density'], sub['q_value'], log_x=True)
    _add_significance_line(ax)
    _style_ax(
        ax,
        title="Enrichment vs. Mutation Density",
        xlabel="Mutation Density\n(Mutations per Amino Acid Residue)",
        ylabel="Enrichment (Q-Value)",
        log_x=True,
    )
    _add_combined_legend(ax, sub['density'], sub['q_value'], show_median=show_median)


def _panel_pathway_coverage(ax: plt.Axes, df: pd.DataFrame, show_median: bool = True) -> None:
    """
    Panel B – Enrichment vs. Pathway Coverage.
    X: covered / total genes (linear)   Y: q-value (log)
    """
    sub = df[df['num_genes'] > 0].copy()
    sub['coverage_ratio'] = sub['num_covered_genes'] / sub['num_genes']

    x_min = sub['coverage_ratio'].min()
    ax.set_xlim(max(0.0, x_min - 0.03), 1.03)
    _bubble_grid(ax, sub['coverage_ratio'], sub['q_value'], log_x=False)

    if show_median:
        _binned_median_overlay(ax, sub['coverage_ratio'], sub['q_value'], log_x=False)
    _add_significance_line(ax)
    _style_ax(
        ax,
        title="Enrichment vs. Pathway Coverage",
        xlabel="Coverage Ratio\n(Covered Genes / Total Genes)",
        ylabel="Enrichment (Q-Value)",
    )
    _add_combined_legend(ax, sub['coverage_ratio'], sub['q_value'], show_median=show_median)


def _panel_pathway_size(ax: plt.Axes, df: pd.DataFrame, show_median: bool = True) -> None:
    """
    Panel C – Enrichment vs. Pathway Size.
    X: number of genes (log)   Y: q-value (log)
    """
    sub = df[(df['num_genes'] > 0) & (df['num_genes'] < 1500)].copy()

    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}"))
    _bubble_grid(ax, sub['num_genes'], sub['q_value'], log_x=True)

    if show_median:
        _binned_median_overlay(ax, sub['num_genes'], sub['q_value'], log_x=True)
    _add_significance_line(ax)
    _style_ax(
        ax,
        title="Enrichment vs. Pathway Size",
        xlabel="Number of Genes in Pathway",
        ylabel="Enrichment (Q-Value)",
        log_x=True,
    )
    _add_combined_legend(ax, sub['num_genes'], sub['q_value'], show_median=show_median)


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def _render_all(df: pd.DataFrame, save_dir: str, show_median: bool) -> None:
    """Render panel + individual figures into save_dir."""
    os.makedirs(save_dir, exist_ok=True)

    specs = [
        (_panel_mutation_density, "enrichment_vs_mutation_density.png"),
        (_panel_pathway_coverage, "enrichment_vs_pathway_coverage.png"),
        (_panel_pathway_size,     "enrichment_vs_pathway_size.png"),
    ]

    # Combined panel (1 × 3)
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))
    fig.patch.set_facecolor('white')
    for (fn, _), ax in zip(specs, axes):
        fn(ax, df, show_median=show_median)
    fig.tight_layout(w_pad=4)
    panel_path = os.path.join(save_dir, "validations_panel.png")
    fig.savefig(panel_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  → {panel_path}")

    # Individual figures
    for fn, fname in specs:
        fig, ax = plt.subplots(figsize=(6, 6))
        fig.patch.set_facecolor('white')
        fn(ax, df, show_median=show_median)
        fig.tight_layout()
        path = os.path.join(save_dir, fname)
        fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f"  → {path}")


def plot_all_validations() -> None:
    print("Loading data…")
    df = load_data()
    if df is None:
        return
    print(f"[INFO] Loaded combined dataframe with {len(df):,} rows and {df.shape[1]} columns")

    base_dir = os.path.join(FIGURES_P, "supplementary", "validations")

    print("Rendering with median overlay…")
    _render_all(df, os.path.join(base_dir, "with_median"), show_median=True)

    print("Rendering without median overlay…")
    _render_all(df, os.path.join(base_dir, "without_median"), show_median=False)


if __name__ == "__main__":
    plot_all_validations()
