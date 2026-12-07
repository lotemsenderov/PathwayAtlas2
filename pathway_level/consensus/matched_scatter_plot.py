"""Presentation-style scatter for comparing CAMEL and Bailey pathway results."""

from itertools import product
from textwrap import shorten

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np

from definitions import COLOR_MAP


def annotate_points(
    ax, delta, significance, scores, names, threshold, obstacles, highlighted, *,
    annotate_background_extremes=False,
):
    valid = np.isfinite(delta) & np.isfinite(significance)
    plotted_delta = delta[valid & highlighted]
    extreme = plotted_delta.nsmallest(5).index.union(plotted_delta.nlargest(5).index, sort=False)

    scored = scores[valid & highlighted & np.isfinite(scores)]
    nonsignificant = scored[significance.loc[scored.index] <= threshold]
    high_consensus = nonsignificant[nonsignificant >= scored.quantile(0.75)].sort_values(ascending=False)
    label_indices = extreme.union(high_consensus.index, sort=False)
    if annotate_background_extremes:
        background_delta = delta[valid & ~highlighted]
        label_indices = label_indices.union(background_delta.nsmallest(5).index, sort=False)
        label_indices = label_indices.union(background_delta.nlargest(5).index, sort=False)
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer).padded(-4)
    occupied = [artist.get_window_extent(renderer).padded(3) for artist in obstacles]

    for index in label_indices:
        x, y = delta.loc[index], significance.loc[index]
        name = str(names.loc[index]).removesuffix(" - Homo sapiens (human)")
        name = name.split(", ", 1)[0].replace(" signaling pathway", " signaling")
        label = shorten(name, width=36, placeholder="…")
        side = -1 if x > sum(ax.get_xlim()) / 2 else 1
        annotation = ax.annotate(
            label, xy=(x, y), textcoords="offset points", xytext=(10 * side, 12),
            fontsize=10, color="#20242b", ha="right" if side < 0 else "left",
            bbox=dict(boxstyle="round,pad=0.19", fc="white", ec="none", alpha=0.9),
            arrowprops=dict(arrowstyle="-", color="#535e68", linewidth=0.7, shrinkB=4),
            zorder=5,
        )
        # Try nearby offsets and keep the label clear of the legend and prior callouts.
        fallback = None
        vertical_offsets = (12, 30, 48, 66, 84, -14, -32, -50, -68, -86)
        for distance, offset in product((10, 32, 58, 86), vertical_offsets):
            position = (distance * side, offset)
            annotation.set_position(position)
            annotation.update_positions(renderer)
            annotation.update_bbox_position_size(renderer)
            box = annotation.get_bbox_patch().get_window_extent(renderer).padded(2)
            if (bounds.contains(*box.min) and bounds.contains(*box.max)
                    and not any(box.overlaps(other) for other in occupied)):
                if fallback is None:
                    fallback = (position, box)
                leader = annotation.arrow_patch
                leader_path = leader.get_transform().transform_path(leader.get_path())
                if not any(leader_path.intersects_bbox(other, filled=False) for other in occupied):
                    break
        else:
            if fallback is not None:
                position, box = fallback
                annotation.set_position(position)
        occupied.append(box)


def save_scatter(
    delta, significance, scores, highlighted, *, output_stem, background_label, names,
    highlight_label=None, fdr_label="FDR(p-value)", score_label="Mean Consensus Score",
    cutoff=0.05, background_size=140, background_alpha=0.9, highlight_size=240,
    highlight_groups=None, background_color="#BBBBBB", annotate_background_extremes=False,
):
    fig, ax = plt.subplots(figsize=(12, 7))
    background = ~highlighted
    selected_scores = scores[highlighted].sort_values(na_position="first")
    selected = selected_scores.index

    ax.scatter(delta[background], significance[background], color=background_color, s=background_size,
               alpha=background_alpha, linewidths=0, zorder=2)
    finite_scores = selected_scores.dropna()
    if highlight_groups is None:
        cmap = mcolors.LinearSegmentedColormap.from_list("white_to_black", ["white", "#000000"])
        norm = mcolors.Normalize(
            vmin=finite_scores.min() if len(finite_scores) else 0,
            vmax=finite_scores.max() if len(finite_scores) else 1,
        )
        colored = ax.scatter(
            delta.loc[selected], significance.loc[selected], c=selected_scores,
            cmap=cmap.with_extremes(bad="white"), norm=norm, plotnonfinite=True,
            s=highlight_size, linewidths=1.0, edgecolors="dimgray", zorder=3,
        )
    else:
        for _, color, group, marker in highlight_groups:
            ax.scatter(delta[group], significance[group], color=color, marker=marker, s=highlight_size,
                       alpha=0.9, linewidths=0.35, edgecolors="white", zorder=3)

    threshold = -np.log10(cutoff)
    left, right = ax.get_xlim()
    xmin, xmax = min(-0.05, left), max(0.175, right)
    ymax = max(ax.get_ylim()[1] * 1.13, threshold * 1.1)
    ax.fill_between([xmin, xmax], 0, threshold,
                    color=COLOR_MAP["grey"], alpha=0.17, zorder=0, linewidth=0)
    for color, left, right, alpha in [
        ("benign", xmin, 0, np.linspace(0.28, 0, 256)),
        ("pathogenic", 0, xmax, np.linspace(0, 0.35, 256)),
    ]:
        gradient = np.empty((1, len(alpha), 4))
        gradient[..., :3] = mcolors.to_rgb(COLOR_MAP[color])
        gradient[..., 3] = alpha
        ax.imshow(gradient, aspect="auto", extent=[left, right, threshold, ymax], zorder=0)

    ax.set(xlim=(xmin, xmax), ylim=(0, ymax))
    ax.set_xlabel(r"CAMEL $\Delta\mu$", fontsize=16)
    ax.set_ylabel(f"-log₁₀({fdr_label})", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(0.10 if xmax - xmin > 0.5 else 0.05))

    if highlight_groups is None and len(finite_scores):
        colorbar = fig.colorbar(colored, ax=ax, pad=0.02, fraction=0.04, shrink=0.8, aspect=30)
        colorbar.set_label(score_label, fontsize=16)
        colorbar.set_ticks([])

    ax.axhline(threshold, color="#555555", linewidth=2.0, linestyle="--", alpha=0.6)
    ax.axvline(0, color="#555555", linewidth=2.0, linestyle="--", alpha=0.6)
    cutoff_annotation = ax.text(
        0.98, threshold + 0.08, f"{fdr_label} = {cutoff:g}", color="#555555",
        fontsize=14, ha="right", va="bottom", transform=ax.get_yaxis_transform(),
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85, ec="#CCCCCC"),
    )

    handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=background_color,
               markeredgecolor="none", markersize=8, label=background_label),
    ]
    if highlight_groups is not None:
        handles[:0] = [
            Line2D([], [], marker="o", linestyle="none", markerfacecolor=color,
                   markeredgecolor="none", markersize=7, label=label)
            for label, color, _, _ in highlight_groups if label is not None
        ]
    elif highlight_label:
        handles.insert(0, Line2D(
            [], [], marker="o", linestyle="none", markerfacecolor="#FFFFFF",
            markeredgecolor="dimgray", markersize=9, label=highlight_label,
        ))
    legend = ax.legend(handles=handles, fontsize=10 if highlight_groups is not None else 14,
                       loc="lower right", framealpha=0.85, edgecolor="#CCCCCC")

    fig.tight_layout()
    annotate_points(
        ax, delta, significance, scores, names, threshold, [legend, cutoff_annotation], highlighted,
        annotate_background_extremes=annotate_background_extremes,
    )
    with plt.rc_context({"svg.fonttype": "none"}):
        for extension in (".png", ".pdf"):
            fig.savefig(output_stem.with_suffix(extension), dpi=300, bbox_inches="tight")
    plt.close(fig)
