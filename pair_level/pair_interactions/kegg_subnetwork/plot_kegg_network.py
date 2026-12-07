"""Render the annotated IntAct network using the existing contour geometry."""

import textwrap

from functional_network_figures import (
    GENE_TEXT, RADIUS, bounds, edge_lines, label_width, place_caption, polygon_patch, regions,
)

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.cm import ScalarMappable
from shapely.geometry import LineString, box
from shapely.ops import nearest_points, unary_union

from match_kgml import pair

DIRECT_COLOR = "#304e70"
TWO_STEP_COLOR = "#815b99"


def plot_network(out, network, names, selected, positions):
    edges = [edge["data"] for edge in network["elements"]["edges"]]
    (x0, y0), (x1, y1) = bounds(positions, names, padding=70)
    aspect = (x1 - x0) / (y1 - y0)
    width = 17
    height = max(10, min(17, 13 / aspect + 1.35))
    fig = plt.figure(figsize=(width, height), facecolor="white")
    fig.text(.04, .956, "KEGG-supported subnetworks in the pan-cancer IntAct network",
             ha="left", va="top", fontsize=24, fontweight="bold")
    fig.text(.04, .914, f"{len(names)} CAMEL-significant genes  ·  {len(edges)} IntAct interactions",
             ha="left", va="top", fontsize=12, color="#455665")

    ax = fig.add_axes([.035, .04, .725, .83], xlim=(x0, x1), ylim=(y1, y0), aspect="equal")
    ax.axis("off")
    scale = min(width * .725 * 72 / (x1 - x0), height * .83 * 72 / (y1 - y0))
    lines = edge_lines(edges, positions)
    blocked = unary_union([
        *(box(x - label_width(names[g]) / 2, y - RADIUS - 2,
              x + label_width(names[g]) / 2, y + RADIUS + GENE_TEXT + 4)
          for g, (x, y) in positions.items()),
        *(LineString(line).buffer(3) for line in lines),
    ])
    domain = box(x0 + 8, y0 + 8, x1 - 8, y1 - 8)
    for cluster in selected:
        color, number = cluster["overview_color"], cluster["overview_label"]
        region = regions(cluster["genes"], positions, names, reach=300)
        ax.add_patch(polygon_patch(region, color, .20))
        caption = place_caption(region, 31, 27, blocked, domain)
        if caption is None:
            continue
        _, (x, y), footprint = caption
        blocked = blocked.union(footprint)
        edge, _ = nearest_points(region, footprint)
        ax.plot([edge.x, x], [edge.y, y], color=color, lw=1, zorder=2)
        ax.text(x, y, number, ha="center", va="center", fontsize=19 * scale, fontweight="bold",
                bbox=dict(boxstyle="circle,pad=.22", fc="white", ec=color, lw=1), zorder=6)

    for kind, color, alpha, zorder, linestyle in (
        ("background", "#7c8995", .35, 2, "solid"),
        ("weak", TWO_STEP_COLOR, .94, 3, "dashed"),
        ("strong", DIRECT_COLOR, .9, 4, "solid"),
    ):
        chosen = [(edge, line) for edge, line in zip(edges, lines) if edge["overview_support"] == kind]
        ax.add_collection(LineCollection(
            [line for _, line in chosen], colors=color, alpha=alpha, zorder=zorder,
            linestyles=linestyle, linewidths=[(.55 + 2 * edge["mi_score"]) * scale for edge, _ in chosen],
        ))
    annotated = {g for cluster in selected for g in cluster["genes"]}
    for node in network["elements"]["nodes"]:
        data = node["data"]
        g = data["id"]
        x, y = positions[g]
        ax.add_patch(Circle((x, y), RADIUS, facecolor=data["color"], edgecolor="#374151",
                            lw=.9 * scale, zorder=5))
        ax.text(x, y + RADIUS + 3, names[g], ha="center", va="top", fontsize=GENE_TEXT * scale,
                fontweight="bold" if g in annotated else "normal", zorder=6)

    sidebar = fig.add_axes([.775, .16, .20, .71])
    sidebar.axis("off")
    sidebar.text(0, 1, "Pathway clusters", va="top", fontsize=15, fontweight="bold")
    y = .942
    spacing = min(.106, .88 / max(len(selected), 1))
    for cluster in selected:
        name = textwrap.fill(cluster["pathway_name"], width=35)
        color, number = cluster["overview_color"], cluster["overview_label"]
        sidebar.text(.035, y, number, ha="center", va="top", fontsize=9, fontweight="bold",
                     bbox=dict(boxstyle="circle,pad=.27", fc="white", ec=color, lw=1.2))
        sidebar.text(.113, y, name, va="top", fontsize=10.5, fontweight="bold")
        detail_y = y - ((name.count("\n") + 1) * .19 / height) / .71
        counts = f"{len(cluster['strong'])} direct or complex"
        if cluster["weak"]:
            counts += f"  ·  {len(cluster['weak'])} two-step"
        if cluster["unmatched"]:
            counts += f"  ·  {len(cluster['unmatched'])} other"
        sidebar.text(.113, detail_y, f"{cluster['pathway_id']}  ·  {len(cluster['genes'])} genes\n{counts}",
                     va="top", fontsize=8.6, color="#455665")
        y -= spacing

    fig.legend(handles=[
        Line2D([0], [0], lw=1.8, color=DIRECT_COLOR, label="KEGG relation or complex"),
        Line2D([0], [0], lw=1.8, ls="--", color=TWO_STEP_COLOR, label="Two-step KEGG match"),
        Line2D([0], [0], lw=1.2, color="#9da6af", label="Other IntAct edge"),
    ], loc="lower left", bbox_to_anchor=(.77, .085), fontsize=9, frameon=False)
    bar = fig.add_axes([.783, .055, .167, .012])
    limit = network["metadata"]["delta_limit"]
    cmap = LinearSegmentedColormap.from_list("camel", network["metadata"]["colors"])
    cbar = fig.colorbar(ScalarMappable(norm=Normalize(-limit, limit), cmap=cmap), cax=bar,
                        orientation="horizontal", ticks=[-limit, 0, limit])
    cbar.ax.set_xticklabels([f"−{limit:.2f}", "0", f"+{limit:.2f}"], fontsize=8)
    cbar.set_label("Gene CAMEL Δμ", fontsize=9)
    cbar.outline.set_visible(False)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"pan_cancer_kegg_network.{ext}", dpi=300)
    plt.close(fig)
