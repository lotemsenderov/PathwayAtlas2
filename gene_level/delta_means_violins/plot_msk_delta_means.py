"""Compare CAMEL gene effects across MSK gene types."""

import argparse
from itertools import combinations, cycle
from pathlib import Path
import sys
from textwrap import fill

import matplotlib
import numpy as np
import pandas as pd

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgba
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from definitions import *

OUTPUT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = OUTPUT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MSK_LIST = PROJECT_ROOT / "data" / "known_associations" / "MSK_cancerGeneList.tsv"
RESULTS_DIR = PROJECT_ROOT / "results" / "gene_level_results"
EXTREME_LABEL_COUNT = 5


def _entrez_ids(gene_ids):
    return gene_ids.astype("string").str.extract(r"^hsa:(\d+)$", expand=False)


def classify_msk_genes(gene_ids, msk_list=MSK_LIST):
    """Join human KEGG gene IDs to the MSK list by Entrez ID."""
    entries = pd.read_csv(msk_list, sep="\t", usecols=["Entrez Gene ID", "Gene Type"], dtype="string")
    ids = entries["Entrez Gene ID"].str.strip()
    entrez_ids = _entrez_ids(gene_ids)
    if entrez_ids.isna().any():
        raise ValueError("Plottable genes must have human KEGG IDs.")

    types = entries["Gene Type"].str.strip().str.upper().replace(MSK_TYPES)
    types = types.replace("", pd.NA).fillna(UNCLASSIFIED)
    by_id = pd.Series(types[ids.notna()].to_numpy(), index=ids.dropna())
    return entrez_ids.map(by_id).fillna(OUTSIDE_MSK)


def mark_msk_genes(genes, msk_list=MSK_LIST):
    """Match MSK membership, treating unparseable gene IDs as unlisted."""
    msk_ids = pd.read_csv(
        msk_list, sep="\t", usecols=["Entrez Gene ID"], dtype="string"
    )["Entrez Gene ID"].dropna().str.strip()
    return _entrez_ids(genes["gene_id"]).isin(msk_ids)


def gene_type_palette(groups):
    """Include only observed categories, preserving the shared display order."""
    observed = set(groups)
    extra_types = sorted(observed.difference(MSK_TYPE_ORDER, {OUTSIDE_MSK}))
    order = (*MSK_TYPE_ORDER, *extra_types)
    palette = {
        group: color
        for group, color in zip(order, cycle(SET2[:-1]))
        if group in observed
    }
    if OUTSIDE_MSK in observed:
        palette[OUTSIDE_MSK] = OUTSIDE_MSK_COLOR
    return palette


def gene_type_memberships(gene_types):
    """Return plot groups, with dual-role genes included in both cancer gene roles."""
    groups = set(gene_types) - {NEITHER, DUAL_ROLE}
    if gene_types.eq(DUAL_ROLE).any():
        groups.update(CANCER_GENE_ROLES)

    memberships = {group: gene_types.eq(group) for group in gene_type_palette(groups)}
    dual_role = gene_types.eq(DUAL_ROLE)
    for role in CANCER_GENE_ROLES:
        if role in memberships:
            memberships[role] |= dual_role
    return memberships


def load_gene_effects(results_path):
    columns = {"gene_id", "gene_name", "delta_means"}
    genes = pd.read_csv(results_path, usecols=columns.__contains__)
    if "gene_name" not in genes:
        genes["gene_name"] = genes["gene_id"]
    genes = genes.loc[np.isfinite(genes["delta_means"])].copy()
    gene_types = classify_msk_genes(genes["gene_id"], MSK_LIST)
    members = gene_type_memberships(gene_types)
    neither = gene_types.eq(NEITHER)
    if neither.any():
        members[NEITHER] = neither
    if not members:
        return genes.iloc[:0]
    return pd.concat(
        [genes.loc[mask].assign(gene_type=group) for group, mask in members.items()],
        ignore_index=True,
    )


def compare_gene_types(genes, groups):
    effects = {
        group: genes.loc[genes["gene_type"].eq(group)].set_index("gene_id", verify_integrity=True)["delta_means"]
        for group in groups
    }
    comparisons = []
    for left, right in combinations(groups, 2):
        a, b = effects[left], effects[right]
        shared = a.index.intersection(b.index)
        a = a.drop(shared)
        b = b.drop(shared)
        if a.empty or b.empty:
            continue
        p_value = mannwhitneyu(a, b, alternative="two-sided").pvalue
        comparisons.append((left, right, len(a), len(b), p_value))

    if not comparisons:
        return []
    adjusted = multipletests([row[-1] for row in comparisons], method="holm")[1]
    return [(left, right, n_a, n_b, raw, p_adj)
            for (left, right, n_a, n_b, raw), p_adj in zip(comparisons, adjusted)]


def add_significance_brackets(ax, groups, comparisons, *, horizontal):
    positions = {group: index for index, group in enumerate(groups)}
    significant = [
        (positions[left], positions[right], "**" if p_adj < 0.01 else "*")
        for left, right, _, _, _, p_adj in comparisons
        if p_adj < 0.05
    ]
    if not significant:
        return
    significant.sort(key=lambda bracket: bracket[1] - bracket[0])

    get_limits, set_limits = (ax.get_xlim, ax.set_xlim) if horizontal else (ax.get_ylim, ax.set_ylim)
    low, high = get_limits()
    span = high - low
    tick = 0.022 * span
    spacing = 0.078 * span
    for index, (left, right, stars) in enumerate(significant):
        end = high + index * spacing
        category = [left, left, right, right]
        effect = [end - tick, end, end, end - tick]
        x, y = (effect, category) if horizontal else (category, effect)
        ax.plot(x, y, color="0.25", linewidth=0.9, solid_capstyle="round")
        middle = (left + right) / 2
        if horizontal:
            ax.annotate(stars, (end, middle), xytext=(4, 0), textcoords="offset points",
                        ha="left", va="center_baseline", fontsize=12, fontweight="bold")
        else:
            ax.annotate(stars, (middle, end), xytext=(0, 1), textcoords="offset points",
                        ha="center", va="bottom", fontsize=12, fontweight="bold")
    set_limits(low, high + len(significant) * spacing)


def draw_violins(ax, genes, palette, *, horizontal):
    import seaborn as sns

    groups = list(palette)
    counts = genes["gene_type"].value_counts()
    labels = [
        f"{group}  (n={counts.get(group, 0):,})" if horizontal
        else f"{fill(group, width=15)}\n(n={counts.get(group, 0):,})"
        for group in groups
    ]
    x, y = ("delta_means", "gene_type") if horizontal else ("gene_type", "delta_means")
    sns.violinplot(
        data=genes, x=x, y=y, order=groups, hue="gene_type", hue_order=groups,
        palette=palette, legend=False, dodge=False, inner="quartile", cut=0,
        saturation=1, linewidth=1.5, ax=ax,
    )

    for body in ax.collections:
        if isinstance(body, PolyCollection):
            rgb = body.get_facecolor()[0, :3]
            body.set_facecolor(to_rgba(rgb, alpha=0.65))
            body.set_edgecolor(rgb)

    if horizontal:
        ax.set(xlabel=r"$\Delta\mu$", ylabel="")
        ax.set_yticks(range(len(groups)), labels)
        effect_axis = ax.axvline
    else:
        ax.set(xlabel="", ylabel=r"$\Delta\mu$")
        ax.set_xticks(range(len(groups)), labels)
        effect_axis = ax.axhline

    effect_axis(0, color="black", linestyle="--", linewidth=1, alpha=0.5, zorder=1)
    sns.despine(ax=ax, left=horizontal, bottom=not horizontal)


def scatter_gene_effects(ax, genes, groups, *, horizontal):
    positions = {group: index for index, group in enumerate(groups)}
    jitter = np.random.default_rng(0).uniform(-0.13, 0.13, len(genes))
    categories = genes["gene_type"].map(positions) + jitter

    for group in groups:
        members = genes["gene_type"].eq(group)
        effects = genes.loc[members, "delta_means"]
        category = categories.loc[members]
        x, y = (effects, category) if horizontal else (category, effects)
        ax.scatter(x, y, s=5, color="#20242b", alpha=0.08 if group == OUTSIDE_MSK else 0.25,
                   linewidths=0, zorder=2.5, rasterized=True)
    return categories


def annotate_extreme_genes(ax, genes, categories, groups, *, horizontal, include_negative_oncogenes=False):
    for group in groups:
        members = genes.loc[genes["gene_type"].eq(group)]
        selected = members["delta_means"].abs().nlargest(EXTREME_LABEL_COUNT).index
        if include_negative_oncogenes and group == ONCOGENE:
            negative = members.loc[members["delta_means"].lt(0)]
            selected = selected.union(negative.nsmallest(EXTREME_LABEL_COUNT, "delta_means").index)
        if len(selected):
            annotate_gene_effects(ax, members.loc[selected], categories, horizontal=horizontal)


def annotate_gene_effects(ax, selected, categories, *, horizontal):
    selected = selected.sort_values("delta_means")
    effects = selected["delta_means"].to_numpy()
    low, high = ax.get_xlim() if horizontal else ax.get_ylim()
    span = high - low
    min_spacing = span * (0.075 if horizontal else 0.048)
    label_effects = effects.copy()
    for i in range(1, len(label_effects)):
        label_effects[i] = max(label_effects[i], label_effects[i - 1] + min_spacing)
    label_effects -= (label_effects - effects).mean()
    padding = 0.06 * span
    spacing_offsets = np.arange(len(label_effects)) * min_spacing
    label_effects = np.clip(
        label_effects,
        low + padding + spacing_offsets,
        high - padding - spacing_offsets[::-1],
    )

    label_category = round(categories.loc[selected.index[0]]) + (-0.37 if horizontal else 0.24)
    names = selected["gene_name"].fillna(selected["gene_id"])
    point_categories = categories.loc[selected.index]
    x, y = (effects, point_categories) if horizontal else (point_categories, effects)
    ax.scatter(x, y, s=21, color="#20242b", edgecolors="white", linewidths=0.5, zorder=5)
    for name, effect, category, label_effect in zip(names, effects, point_categories, label_effects):
        point = (effect, category) if horizontal else (category, effect)
        label = (label_effect, label_category) if horizontal else (label_category, label_effect)
        ax.annotate(
            name, xy=point, xytext=label, ha="center" if horizontal else "left", va="center",
            fontsize=9, color="#20242b", zorder=6,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92),
            arrowprops=dict(arrowstyle="-", color="0.35", linewidth=0.7, shrinkB=3),
        )


def plot_violins(genes, output_path, comparisons, *, horizontal):
    palette = gene_type_palette(genes["gene_type"])
    fig, ax = plt.subplots(figsize=(10, 5.8) if horizontal else (11.8, 6))
    draw_violins(ax, genes, palette, horizontal=horizontal)
    ax.set_title("CAMEL gene effects by MSK gene type (all genes)")
    categories = scatter_gene_effects(ax, genes, palette, horizontal=horizontal)
    add_significance_brackets(ax, list(palette), comparisons, horizontal=horizontal)
    annotate_extreme_genes(
        ax, genes, categories, CANCER_GENE_ROLES, horizontal=horizontal, include_negative_oncogenes=True,
    )
    fig.text(0.5, 0.015,
             "Pairwise Mann–Whitney U tests with Holm adjustment.  * p < 0.05   ** p < 0.01"
             "\nShared genes are excluded from the comparison between their two groups.",
             ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(output_path, bbox_inches="tight", dpi=600)
    plt.close(fig)


def main():
    from definitions import set_paper_palette

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=RESULTS_DIR / "pan_cancer_gene_distances.csv",
        help="CAMEL gene-level results CSV (default: pan-cancer).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=OUTPUT_DIR,
        help="Directory for the two PNGs (default: beside this script).",
    )
    args = parser.parse_args()
    genes = load_gene_effects(args.results)
    if genes.empty:
        parser.error(f"No genes with finite delta means in {args.results}.")

    groups = list(gene_type_palette(genes["gene_type"]))
    comparisons = compare_gene_types(genes, groups)
    for left, right, n_a, n_b, raw, adjusted in comparisons:
        print(f"{left} (n={n_a:,}) vs {right} (n={n_b:,}): p={raw:.4g}, Holm p={adjusted:.4g}")

    set_paper_palette()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cohort = args.results.stem.removesuffix("_gene_distances")
    for suffix, horizontal in (("", True), ("_vertical", False)):
        output_path = args.output_dir / f"{cohort}_msk_delta_means_split_violin{suffix}.png"
        plot_violins(genes, output_path, comparisons, horizontal=horizontal)
        print(f"Saved {output_path}")

    for group in gene_type_palette(genes["gene_type"]):
        print(f"{group}: {genes['gene_type'].eq(group).sum():,}")


if __name__ == "__main__":
    main()
