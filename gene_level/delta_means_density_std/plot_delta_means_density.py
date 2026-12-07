"""Plot significant CAMEL gene effects and gene-list membership by SD band."""

import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.ticker import MaxNLocator

OUTPUT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = OUTPUT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from gene_level.delta_means_violins.plot_msk_delta_means import (
    CANCER_GENE_ROLES,
    DUAL_ROLE,
    NEITHER,
    OUTSIDE_MSK,
    classify_msk_genes,
    gene_type_memberships,
    gene_type_palette,
)
from gene_level.mutsig_gene_types import match_mutsig_drivers

RESULTS = PROJECT_ROOT / "results" / "gene_level_results" / "pan_cancer_gene_distances.csv"
# Use the same cutoff as the significant panel of the MutSig violin plot.
Q_THRESHOLD = 0.025
MUTSIG_DRIVERS = "MutSig drivers"
OTHER_GENES = "Other significant genes"
MUTSIG_PALETTE = {MUTSIG_DRIVERS: "#4c78a8", OTHER_GENES: "#a4adb6"}
BACKGROUND_GROUPS = {OTHER_GENES, OUTSIDE_MSK}


def save_figure(fig, output):
    for suffix in (".png", ".pdf"):
        path = output.with_suffix(suffix)
        fig.savefig(path, dpi=300)
        print(f"Saved {path}")
    plt.close(fig)


def shade_bands(ax, edges, offsets):
    for offset, left, right in zip(offsets[:-1], edges[:-1], edges[1:]):
        if offset % 2 == 0:
            ax.axvspan(left, right, color="#eef2f6", zorder=0)
    for offset, edge in zip(offsets[1:-1], edges[1:-1]):
        ax.axvline(edge, color="#495768" if offset == 0 else "#aab4bf",
                   linewidth=1.2 if offset == 0 else 0.7, linestyle="--", zorder=1)
    ax.spines[["top", "right"]].set_visible(False)


def plot_band_shares(ax, bands, members, palette, offsets, edges, *, row_labels=True):
    groups = [group for group in palette if group != OTHER_GENES]
    positions = np.arange(len(groups))[::-1]
    centers = (edges[:-1] + edges[1:]) / 2
    font_size = 8 if len(offsets) > 5 else 9
    for center, offset in zip(centers, offsets[:-1]):
        selected = members.loc[bands.eq(offset)]
        total = len(selected)
        for position, group in zip(positions, groups):
            count = selected[group].sum()
            share = f"{count / total:.1%}" if total else "—"
            ax.text(center, position, f"{share} ({count:,}/{total:,})",
                    ha="center", va="center", fontsize=font_size, color="#253f5e")

    labels = ["MutSig share" if group == MUTSIG_DRIVERS else group for group in groups]
    ax.set_yticks(positions, labels if row_labels else [], fontsize=9)
    if row_labels and len(groups) > 1:
        for label, group in zip(ax.get_yticklabels(), groups):
            label.set_color(tuple(0.56 * channel for channel in to_rgb(palette[group])))
    ax.set(ylim=(-0.5, len(groups) - 0.5))
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", bottom=False)
    ax.spines[["left", "bottom"]].set_visible(False)
    sigma_ax = ax.secondary_xaxis("top")
    sigma_ax.set_xticks(
        edges, ["Mean" if offset == 0 else f"{offset:+d}σ".replace("-", "−") for offset in offsets],
    )
    sigma_ax.tick_params(labelsize=9, length=3)
    sigma_ax.spines["top"].set_color("#aab4bf")


def draw_density(ax, kde, edges, *, grid_size):
    grid = np.linspace(edges[0], edges[-1], grid_size)
    density = kde(grid)
    ax.fill_between(grid, density, color="#d3dbe4", alpha=0.8, zorder=2)
    ax.plot(grid, density, color="#33475b", linewidth=1.6, zorder=3)
    ax.tick_params(axis="x", bottom=False)
    return density.max()


def draw_gene_points(ax, genes, members, palette, positions, *, overview):
    effects = genes["delta_means"]
    dual_role = genes["dual_role"].to_numpy()
    for group in reversed(palette):
        mask = members[group].to_numpy()
        background = group in BACKGROUND_GROUPS
        size = (6 if background else 15) if overview else (23 if background else 30)
        alpha = (0.22 if background else 0.88) if overview else 1
        regular = mask & ~dual_role
        ax.scatter(effects[regular], positions[regular], color=palette[group], s=size,
                   alpha=alpha, linewidths=0, rasterized=overview, zorder=2 if background else 3)
        if group in CANCER_GENE_ROLES and (mask & dual_role).any():
            half = "left" if group == CANCER_GENE_ROLES[0] else "right"
            dual = mask & dual_role
            ax.scatter(effects[dual], positions[dual], color=palette[group], s=size,
                       marker=MarkerStyle("o", fillstyle=half), linewidths=0,
                       rasterized=overview, zorder=4)


def plot_density(genes, members, palette, bands, offsets, mean, sd, kde, output, list_name):
    edges = mean + offsets * sd
    rows = sum(group != OTHER_GENES for group in palette)
    fig, (bands_ax, density_ax, scatter_ax) = plt.subplots(
        3, 1, sharex=True, figsize=(max(10, 1.07 * (len(offsets) - 1) + 1.65), 5.4 + 0.34 * rows),
        layout="constrained", gridspec_kw={"height_ratios": [0.34 * rows, 3.5, 0.6], "hspace": 0.04},
    )
    for ax in (bands_ax, density_ax, scatter_ax):
        shade_bands(ax, edges, offsets)

    plot_band_shares(bands_ax, bands, members, palette, offsets, edges)
    peak = draw_density(density_ax, kde, edges, grid_size=max(600, 40 * len(offsets)))
    density_ax.set(ylabel="Density", ylim=(0, peak * 1.1))
    density_ax.spines["bottom"].set_visible(False)

    jitter = np.random.default_rng(0).uniform(0.12, 0.88, len(genes))
    draw_gene_points(scatter_ax, genes, members, palette, jitter, overview=True)
    scatter_ax.spines["left"].set_visible(False)
    scatter_ax.set(xlim=(edges[0], edges[-1]), ylim=(0, 1), yticks=[],
                   ylabel="Genes", xlabel=r"CAMEL $\Delta\mu$")
    density_ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=color,
                   label=f"{group} (n={members[group].sum():,})")
            for group, color in palette.items()
        ],
        loc="upper right", frameon=False,
    )
    fig.suptitle(f"CAMEL gene-effect density and {list_name} membership", fontsize=17, fontweight="bold")
    note = "Percentages use all genes in each band."
    if genes["dual_role"].any():
        note += " Split markers count toward both cancer roles."
    bands_ax.set_title(
        f"CAMEL q < {Q_THRESHOLD:g}   •   Mean Δμ = {mean:.4f}   •   SD = {sd:.4f}\n{note}",
        fontsize=10, pad=24,
    )
    save_figure(fig, output)


def plot_sd_zoom(genes, members, palette, bands, mean, sd, kde, output, list_name):
    offset_pairs = ((-4, -2), (2, 4))
    panels = [
        genes.loc[bands.ge(left) & bands.lt(right)].sort_values("delta_means", kind="stable")
        for left, right in offset_pairs
    ]
    max_rows = max(map(len, panels))
    if not max_rows:
        return

    share_rows = sum(group != OTHER_GENES for group in palette)
    gene_height = max(1.5, 0.22 * max_rows)
    share_height = 0.33 * share_rows
    fig, (bands_axes, density_axes, gene_axes) = plt.subplots(
        3, 2, sharex="col", figsize=(11.5, 2.9 + share_height + gene_height), layout="constrained",
        gridspec_kw={"height_ratios": [share_height, 1.45, gene_height]},
    )
    density_axes[1].sharey(density_axes[0])
    density_axes[1].tick_params(axis="y", labelleft=False)
    peaks = []
    for column, ((left, right), panel, bands_ax, density_ax, gene_ax) in enumerate(
        zip(offset_pairs, panels, bands_axes, density_axes, gene_axes)
    ):
        offsets = np.arange(left, right + 1)
        edges = mean + offsets * sd
        for ax in (bands_ax, density_ax, gene_ax):
            shade_bands(ax, edges, offsets)

        panel_members = members.loc[panel.index]
        plot_band_shares(bands_ax, bands.loc[panel.index], panel_members, palette,
                         offsets, edges, row_labels=column == 0)
        peaks.append(draw_density(density_ax, kde, edges, grid_size=200))

        positions = np.arange(len(panel))
        gene_ax.set_yticks(positions, panel["label"], fontsize=8)
        gene_ax.tick_params(axis="y", length=0, pad=4)
        for index, label in zip(panel.index, gene_ax.get_yticklabels()):
            groups = panel_members.columns[panel_members.loc[index]]
            if len(groups) == 1 and groups[0] not in BACKGROUND_GROUPS:
                label.set_color(tuple(0.68 * channel for channel in to_rgb(palette[groups[0]])))
                label.set_fontweight("bold")
            elif len(groups) > 1:
                label.set_fontweight("bold")
        gene_ax.hlines(positions, edges[0], edges[-1], color="#e0e5ea", linewidth=0.5, zorder=1)
        draw_gene_points(gene_ax, panel, panel_members, palette, positions, overview=False)
        gene_ax.set(xlim=(edges[0], edges[-1]), ylim=(max_rows - 0.5, -0.5),
                    xlabel=r"CAMEL $\Delta\mu$")
        gene_ax.xaxis.set_major_locator(MaxNLocator(nbins=5))

    density_axes[0].set(ylabel="Density", ylim=(0, max(peaks) * 1.1))
    fig.suptitle(f"CAMEL gene effects in the third and fourth SD bands ({list_name})",
                 fontsize=15, fontweight="bold")
    note = "Split markers count toward both cancer roles." if list_name == "MSK" else "MutSig drivers in blue."
    fig.supxlabel(f"CAMEL q < {Q_THRESHOLD:g}   •   {note}   •   Percentages use all genes in each band.",
                  fontsize=10)
    save_figure(fig, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS, help="CAMEL gene-level results CSV.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Directory for the PNGs and PDFs.")
    parser.add_argument("--gene-list", choices=("mutsig", "msk", "both"), default="both",
                        help="Gene membership to display (default: both).")
    args = parser.parse_args()

    genes = pd.read_csv(args.results, usecols=["gene_id", "gene_name", "delta_means", "q_value"])
    significant = genes["q_value"].between(0, Q_THRESHOLD, inclusive="left")
    genes = genes.loc[significant & np.isfinite(genes["delta_means"])].copy()
    effects = genes["delta_means"]
    if len(effects) < 2 or effects.min() == effects.max():
        parser.error(
            f"At least two distinct finite delta means with q < {Q_THRESHOLD:g} are needed in {args.results}."
        )
    genes["label"] = genes["gene_name"].fillna(genes["gene_id"])
    mean, sd = effects.mean(), effects.std(ddof=1)
    z_scores = (effects - mean) / sd
    offsets = np.arange(np.floor(z_scores.min()), np.ceil(z_scores.max()) + 1, dtype=int)
    # The upper boundary of the last band includes any genes exactly on that boundary.
    bands = np.floor(z_scores).astype(int).clip(upper=offsets[-2])
    kde = gaussian_kde(effects)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort = args.results.stem.removesuffix("_gene_distances")
    for name, list_name in (("mutsig", "MutSig"), ("msk", "MSK")):
        if args.gene_list not in (name, "both"):
            continue
        if name == "msk":
            gene_types = classify_msk_genes(genes["gene_id"])
            groups = gene_type_memberships(gene_types)
            if gene_types.eq(NEITHER).any():
                groups[NEITHER] = gene_types.eq(NEITHER)
            palette = gene_type_palette(groups)
            members = pd.DataFrame(groups)
            genes["dual_role"] = gene_types.eq(DUAL_ROLE)
        else:
            matched = match_mutsig_drivers(genes["gene_name"])
            palette = MUTSIG_PALETTE
            members = pd.DataFrame({MUTSIG_DRIVERS: matched, OTHER_GENES: ~matched})
            genes["dual_role"] = False

        output = args.output_dir / f"{cohort}_{name}_delta_means_density"
        plot_density(genes, members, palette, bands, offsets, mean, sd, kde, output, list_name)
        plot_sd_zoom(genes, members, palette, bands, mean, sd, kde,
                     output.with_name(f"{output.name}_sd3_4_zoom"), list_name)


if __name__ == "__main__":
    main()
