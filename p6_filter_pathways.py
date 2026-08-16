from __future__ import annotations
import numpy as np
from definitions import *
from collections import Counter
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
from collections import Counter
from pathlib import Path
import csv
from kegg_api import KeggGene
from kegg_api import KeggApi
import sys
from figures.consensus.mappings import s2_pathway_to_hsa


 
def compute_overlap_score(pathways: dict[str, set[str]]) -> float:
    """
    Compute the mean number of pathways each gene appears in.
    A score of 1.0 means perfectly non-redundant. Higher = more redundant.

    This is the primary metric from Stoney et al. (2018).
    Kept for reference; prefer compute_jaccard_overlap_score for size-aware redundancy.
    """
    gene_counts = Counter()
    for genes in pathways.values():
        for g in genes:
            gene_counts[g] += 1

    if len(gene_counts) == 0:
        return 0.0
    return sum(gene_counts.values()) / len(gene_counts)


def hitting_set_cover_with_provenance(
    pathway_metadata_dict: dict[str, dict],
    consensus_pathways: set[str] | None = None,
    gene_coverage: float = 1.0,
) -> tuple[list[str], dict[str, dict]]:
    """
    Hitting set cover that tracks provenance for omitted pathways.
 
    Parameters
    ----------
    pathways : dict
        pathway_id -> set of gene identifiers.
    protected_pathways : set[str], optional
        Pathway IDs that are forced into the cover set before the greedy
        algorithm runs. Their genes are marked as covered immediately.
        Use this for pathways you know a priori are biologically important
        (e.g. core cancer signaling pathways) and must not be dropped
        regardless of their overlap profile.
    gene_coverage : float
        Fraction of genes to cover (GC parameter).
 
    Returns
    -------
    cover_set : list[str]
        Selected pathway IDs (same as original hitting_set_cover).
    omitted_info : dict
        For each omitted pathway, details on what replaced it.
        Keys: pathway IDs that were NOT selected.
        Values: dict with "total_genes", "covered_by", "uncovered_genes".
    """
    if consensus_pathways is None:
        consensus_pathways = set()

    # Validate protected pathways exist in the input
    missing = consensus_pathways - set(pathways.keys())
    if missing:
        print(f"Warning: {len(missing)} protected pathway IDs not found in input "
              f"(already removed by size/category filter?): {missing}")
        consensus_pathways = consensus_pathways - missing
 
    universe = set()
    for metdata in pathway_metadata_dict.values():
        genes = set(metdata["genes_ids"])
        universe |= genes
 
    target = int(np.ceil(len(universe) * gene_coverage))
 
    # Gene frequencies and values
    gene_freq = Counter()
    for metdata in pathway_metadata_dict.values():
        genes = metdata["genes_ids"]
        for g in genes:
            gene_freq[g] += 1
    gene_value = {g: 1.0 / f for g, f in gene_freq.items()}
 
    uncovered = set(universe)
    covered = set()
    cover_set = []
    cover_set_lookup = set()
 
    # Track which cover_set pathway first covered each gene
    gene_covered_by = {}  # gene -> pathway_id that first covered it

    # ---- Seed protected pathways first ----
    for pid in sorted(consensus_pathways):
        cover_set.append(pid)
        cover_set_lookup.add(pid)
        newly_covered = pathways[pid] & uncovered
        for g in newly_covered:
            gene_covered_by[g] = pid
        covered |= newly_covered
        uncovered -= newly_covered
 
    # ---- Greedy algorithm over remaining pathways ----
    while len(covered) < target and uncovered:
        best_pid = None
        best_score = -1.0
 
        for pid, metdata in pathway_metadata_dict.items():
            genes = set(metdata["genes_ids"])
            if pid in cover_set_lookup:
                continue
            size = len(genes)
            if size == 0:
                continue
            uncov_genes = genes & uncovered
            if not uncov_genes:
                continue
            value_sum = sum(gene_value[g] for g in uncov_genes)
            score = value_sum / size
            if score > best_score:
                best_score = score
                best_pid = pid
 
        if best_pid is None:
            break
 
        cover_set.append(best_pid)
        cover_set_lookup.add(best_pid)
 
        # Record which genes this pathway newly covers
        newly_covered = set(pathway_metadata_dict[best_pid]["genes_ids"]) & uncovered
        for g in newly_covered:
            gene_covered_by[g] = best_pid
        covered |= newly_covered
        uncovered -= newly_covered
 
    # Now build provenance for every omitted pathway
    omitted_info = {}
    for pid, metdata in pathway_metadata_dict.items():
        genes = metdata["genes_ids"]
        if pid in cover_set_lookup:
            continue
 
        # For each gene in this omitted pathway, find which cover_set
        # pathway is responsible for it
        covered_by_map = {}  # cover_pid -> set of shared genes
        uncovered_genes = set()
 
        for g in genes:
            if g in gene_covered_by:
                cpid = gene_covered_by[g]
                covered_by_map.setdefault(cpid, set()).add(g)
            else:
                # Gene wasn't covered at all (GC < 1.0)
                uncovered_genes.add(g)
 
        # Build the "covered_by" summary, sorted by contribution
        covered_by = {}
        for cpid, shared in sorted(
            covered_by_map.items(), key=lambda x: -len(x[1])
        ):
            covered_by[cpid] = {
                "name": pathway_metadata_dict.get(str(cpid), {}).get('name', 'Unknown').split(' - Homo')[0],
                "shared_genes": len(shared),
                "percent_of_omitted": round(len(shared) / len(genes) * 100, 1),
                "gene_ids": shared,
            }
 
        omitted_info[pid] = {
            "name": pathway_metadata_dict.get(str(pid), {}).get('name', 'Unknown').split(' - Homo')[0],
            "total_genes": len(genes),
            "genes_accounted_for": len(genes) - len(uncovered_genes),
            "percent_accounted_for": round(
                (len(genes) - len(uncovered_genes)) / max(len(genes), 1) * 100, 1
            ),
            "n_replacing_pathways": len(covered_by),
            "covered_by": covered_by,
        }
 
    return cover_set, omitted_info


 
def save_omitted_pathways_report_csv(
    omitted_info: dict[str, dict],
    save_path: str,
):
    """
    Save the provenance data as a CSV for further analysis.
 
    Columns: omitted_id, omitted_name, omitted_size, replacer_id,
             replacer_name, shared_genes, percent_of_omitted
 
    Each row is one (omitted_pathway, replacer_pathway) pair.
    """ 
    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "omitted_id", "omitted_name", "omitted_size",
            "percent_accounted_for", "replacer_id", "replacer_name",
            "shared_genes", "percent_of_omitted", 
        ])
 
        for pid, info in sorted(omitted_info.items(), key=lambda x: -x[1]["total_genes"]):
            for cpid, cinfo in info["covered_by"].items():
                writer.writerow([
                    pid, info["name"], info["total_genes"],
                    info["percent_accounted_for"],
                    cpid, cinfo["name"],
                    cinfo["shared_genes"], cinfo["percent_of_omitted"],
                ])
 
    print(f"Saved provenance CSV to {save_path}")

def save_omitted_genes_report_csv(
    pathways: dict[str, set[str]],
    cover_set: list[str],
    omitted_info: dict[str, dict],
    save_path: str,
):
    """
    Save a CSV of genes that were dropped by the hitting set cover algorithm —
    i.e. genes that do not appear in any selected pathway.

    Columns: gene_id, n_omitted_pathways, omitted_pathway_ids, omitted_pathway_names

    Each row is one dropped gene.
    """
    # Genes present in at least one selected pathway
    covered_genes: set[str] = set()
    for pid in cover_set:
        covered_genes |= pathways[pid]

    # Reverse map: dropped gene -> list of (pid, name) from omitted pathways
    gene_to_omitted: dict[str, list[tuple[str, str]]] = {}
    for pid, info in omitted_info.items():
        for gene_id in pathways[pid]:
            if gene_id not in covered_genes:
                gene_to_omitted.setdefault(gene_id, []).append((pid, info["name"]))

    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "gene_id", "gene_name", "n_omitted_pathways",
            "omitted_pathway_ids", "omitted_pathway_names",
        ])
        for gene_id, entries in sorted(gene_to_omitted.items(), key=lambda x: -len(x[1])):
            kegg_gene = KeggGene(gene_id)
            gene_names = kegg_gene.ref_names
            if not gene_names:
                print(f"Warning: no gene names available for {gene_id} gene.")
                gene_name = np.nan
            else:
                gene_name = gene_names[0]
            pids = ";".join(pid for pid, _ in entries)
            names = ";".join(name for _, name in entries)
            writer.writerow([gene_id, gene_name, len(entries), pids, names])

    print(f"Saved dropped-genes CSV to {save_path} ({len(gene_to_omitted)} genes)")


def _jaccard_matrix(pathways: dict[str, set[str]]) -> np.ndarray:
    """Compute pairwise Jaccard matrix as numpy array."""
    pids = list(pathways.keys())
    n = len(pids)
    mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            a = pathways[pids[i]]
            b = pathways[pids[j]]
            inter = len(a & b)
            union = len(a | b)
            jac = inter / union if union > 0 else 0.0
            mat[i, j] = jac
            mat[j, i] = jac
    return mat
 
 
def _upper_triangle(mat: np.ndarray) -> np.ndarray:
    """Extract upper triangle values (excluding diagonal)."""
    mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
    return mat[mask]


def compute_jaccard_overlap_score(pathways: dict[str, set[str]]) -> float:
    """
    Mean pairwise Jaccard similarity across all pathway pairs.
    0.0 = perfectly non-redundant; 1.0 = all pathways identical.
    Accounts for pathway size differences (Jaccard normalises by union),
    unlike the Stoney et al. gene-count metric.
    """
    mat = _jaccard_matrix(pathways)
    vals = _upper_triangle(mat)
    return float(np.mean(vals)) if len(vals) > 0 else 0.0


def find_cancer_overlapping_pathways(
    pathways: dict[str, set[str]],
    pathway_metadata: dict[str, dict],
    cancer_pathway_ids: set[str],
    n_std: float = 1.0,
) -> tuple[pd.DataFrame, float]:
    """
    Find non-cancer pathways whose gene content overlaps strongly with at
    least one cancer-related pathway, using a data-driven Jaccard cutoff.

    The threshold is (mean + n_std * std) of the full pairwise Jaccard
    distribution across all pathway pairs in `pathways`.

    Parameters
    ----------
    pathways : dict
        pathway_id -> set of gene identifiers (the filtered/reduced set).
    pathway_metadata : dict
        pathway_id -> metadata dict (needs "name" key).
    cancer_pathway_ids : set[str]
        IDs of pathways considered cancer-related (consensus set).
    n_std : float
        Number of standard deviations above the mean for the threshold.

    Returns
    -------
    df : pd.DataFrame
        One row per qualifying non-cancer pathway, sorted by
        max_jaccard_with_cancer descending.
    threshold : float
        The Jaccard cutoff used.
    """
    pids = list(pathways.keys())
    mat = _jaccard_matrix(pathways)

    vals = _upper_triangle(mat)
    threshold = float(np.mean(vals) + n_std * np.std(vals))
    print(f"Jaccard co-overlap threshold (mean + {n_std}σ): {threshold:.4f}  "
          f"(mean={np.mean(vals):.4f}, std={np.std(vals):.4f})")

    pid_to_idx = {pid: i for i, pid in enumerate(pids)}
    cancer_ids_present = [pid for pid in cancer_pathway_ids if pid in pid_to_idx]

    rows = []
    for pid in pids:
        if pid in cancer_pathway_ids:
            continue
        idx = pid_to_idx[pid]
        cancer_jaccards = {
            cpid: mat[idx, pid_to_idx[cpid]]
            for cpid in cancer_ids_present
        }
        if not cancer_jaccards:
            continue

        above = {cpid: j for cpid, j in cancer_jaccards.items() if j >= threshold}
        if not above:
            continue

        max_j = max(cancer_jaccards.values())
        mean_j = float(np.mean(list(cancer_jaccards.values())))
        top_partner = max(above, key=above.get)

        rows.append({
            "pathway_id": pid,
            "pathway_name": pathway_metadata.get(pid, {}).get("name", "Unknown").split(" - Homo")[0],
            "max_jaccard_with_cancer": round(max_j, 4),
            "mean_jaccard_with_cancer": round(mean_j, 4),
            "n_cancer_partners_above_threshold": len(above),
            "top_cancer_partner_id": top_partner,
            "top_cancer_partner_name": pathway_metadata.get(top_partner, {}).get("name", "Unknown").split(" - Homo")[0],
            "top_cancer_partner_jaccard": round(above[top_partner], 4),
        })

    df = pd.DataFrame(rows).sort_values("max_jaccard_with_cancer", ascending=False).reset_index(drop=True)
    print(f"Found {len(df)} non-cancer pathways above threshold.")
    return df, threshold


# ============================================================================
# Color scheme
# ============================================================================
 
# Custom colormap: light gray -> warm amber -> red -> dark red
JACCARD_CMAP = LinearSegmentedColormap.from_list(
    "jaccard",
    ["#FFFFFF", "#FAC775", "#EF9F27", "#E24B4A", "#791F1F"],
    N=256,
)
 
COLOR_BEFORE = COLOR_MAP['pink']
COLOR_AFTER = COLOR_MAP['teal']
COLOR_MUTED = COLOR_MAP['grey']
COLOR_BG = COLOR_MAP['bg']
 
# ============================================================================
# 2. Jaccard distribution histogram
# ============================================================================
 

def plot_jaccard_heatmap(
    pathways: dict[str, set[str]],
    label: str,
    save_path: str | Path | None = None,
    figsize: tuple = (5.5, 5),
    dpi: int = 300,
    vmax: float = 0.8,
) -> plt.Figure:
    """
    Pairwise Jaccard similarity heatmap, rows/cols ordered by hierarchical
    clustering so redundant pathway blocks appear as visible patches.
    """
    mat = _jaccard_matrix(pathways)
    np.fill_diagonal(mat, 0)

    # Reorder by average-linkage clustering on Jaccard distance
    dist = 1.0 - mat
    np.fill_diagonal(dist, 0)
    Z = linkage(squareform(dist, checks=False), method="average")
    order = leaves_list(Z)
    mat = mat[np.ix_(order, order)]

    n = len(pathways)
    fig, (ax, cax) = plt.subplots(
        1, 2, figsize=figsize,
        gridspec_kw={"width_ratios": [1, 0.04], "wspace": 0.03},
    )

    im = ax.imshow(mat, cmap=JACCARD_CMAP, vmin=0, vmax=vmax,
                   aspect="equal", interpolation="nearest")
    ax.set_title(
        f"Pairwise Jaccard Similarity — {label}\n(n = {n} pathways, clustered)",
        fontsize=10, fontweight=500, pad=6,
    )
    ax.set_xlabel("Pathway (clustered order)", fontsize=8)
    ax.set_ylabel("Pathway (clustered order)", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Jaccard similarity", fontsize=8, labelpad=4)
    cbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8])
    cbar.ax.tick_params(labelsize=7)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved heatmap ({label}) to {save_path}")

    return fig


def plot_pathway_sizes(
    pathways_before: dict[str, set[str]],
    pathways_after: dict[str, set[str]],
    save_path: str | Path | None = None,
    figsize: tuple = (7, 4),
    dpi: int = 300,
) -> plt.Figure:
    """
    Boxplot + strip plot of pathway sizes before and after.
    Shows that set cover doesn't just keep the biggest pathways.
    """
    sizes_before = [len(g) for g in pathways_before.values()]
    sizes_after = [len(g) for g in pathways_after.values()]
 
    df = pd.concat([
        pd.DataFrame({"Pathway size (genes)": sizes_before,
                       "Set": f"Before (n={len(sizes_before)})"}),
        pd.DataFrame({"Pathway size (genes)": sizes_after,
                       "Set": f"After (n={len(sizes_after)})"}),
    ])
 
    fig, ax = plt.subplots(figsize=figsize)
 
    sns.boxplot(
        data=df, x="Set", y="Pathway size (genes)", ax=ax,
        palette=[COLOR_BEFORE, COLOR_AFTER],
        width=0.4, linewidth=0.8, fliersize=3,
        boxprops=dict(alpha=0.6),
    )
    sns.stripplot(
        data=df, x="Set", y="Pathway size (genes)", ax=ax,
        palette=[COLOR_BEFORE, COLOR_AFTER],
        size=3, alpha=0.4, jitter=0.15,
    )
 
    ax.set_xlabel("")
    ax.set_ylabel("Pathway size (number of genes)", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)
 
    # Add median annotations
    for i, sizes in enumerate([sizes_before, sizes_after]):
        med = np.median(sizes)
        ax.annotate(
            f"median = {med:.0f}",
            xy=(i, med), xytext=(i + 0.3, med + max(sizes) * 0.05),
            fontsize=8, color=COLOR_MUTED,
            arrowprops=dict(arrowstyle="-", color=COLOR_MUTED, lw=0.5),
        )
 
    fig.tight_layout()
 
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved size distribution to {save_path}")


def plot_cancer_overlapping_pathways(
    df: pd.DataFrame,
    threshold: float,
    top_n: int = 30,
    save_path: str | Path | None = None,
    figsize: tuple = (9, 7),
    dpi: int = 300,
) -> plt.Figure:
    """
    Lollipop plot of non-cancer pathways ranked by their max Jaccard
    similarity with any cancer-related pathway.

    Each lollipop head is coloured by max Jaccard value; the dashed
    vertical line marks the threshold (mean + 1σ). Pathway names on
    the y-axis make the plot directly interpretable.
    """
    top = df.head(top_n).sort_values("max_jaccard_with_cancer").copy()

    fig, ax = plt.subplots(figsize=figsize)

    y = np.arange(len(top))

    # Stems
    ax.hlines(y, 0, top["max_jaccard_with_cancer"],
              color="#E0E0E0", linewidth=1.2, zorder=1)

    # Heads coloured by value
    sc = ax.scatter(
        top["max_jaccard_with_cancer"], y,
        c=top["max_jaccard_with_cancer"],
        cmap=JACCARD_CMAP,
        vmin=threshold * 0.9,
        vmax=top["max_jaccard_with_cancer"].max(),
        s=55, zorder=3, linewidths=0.4, edgecolors="white",
    )

    # Threshold line
    ax.axvline(threshold, color="#AAAAAA", linestyle="--", linewidth=1.0, zorder=2)
    ax.text(
        threshold + 0.003, len(top) - 0.3,
        f"μ + σ = {threshold:.3f}",
        fontsize=7.5, color="#888888", va="top",
    )

    # Annotate top-partner name on the highest bars
    for _, row in top.tail(5).iterrows():
        ax.text(
            row["max_jaccard_with_cancer"] + 0.003,
            top.index.get_loc(row.name),
            row["top_cancer_partner_name"][:35],
            va="center", fontsize=6.5, color=COLOR_MUTED,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(top["pathway_name"].str[:50], fontsize=7.5)
    ax.set_xlabel("Max Jaccard similarity with a cancer-related pathway", fontsize=10)
    ax.set_xlim(0, top["max_jaccard_with_cancer"].max() * 1.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=8)

    cbar = fig.colorbar(sc, ax=ax, pad=0.01, shrink=0.5)
    cbar.set_label("Max Jaccard with cancer pathway", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved cancer-overlapping pathways plot to {save_path}")

    return fig


def _max_jaccard_per_pathway(pathways: dict[str, set[str]]) -> np.ndarray:
    """For each pathway, the highest Jaccard it has with any other pathway."""
    mat = _jaccard_matrix(pathways)
    np.fill_diagonal(mat, 0)
    return np.max(mat, axis=1)


def plot_redundancy_reduction_bars(
    pathways_before: dict[str, set[str]],
    pathways_after: dict[str, set[str]],
    threshold: float = 0.3,
    save_path: str | Path | None = None,
    figsize: tuple = (4, 5),
    dpi: int = 300,
) -> plt.Figure:
    """
    Before/after bar chart of pathways that have at least one near-duplicate
    (max Jaccard > threshold). Focuses on the redundancy story alone.
    """
    max_j_before = _max_jaccard_per_pathway(pathways_before)
    max_j_after  = _max_jaccard_per_pathway(pathways_after)

    n_high_before = int(np.sum(max_j_before > threshold))
    n_high_after  = int(np.sum(max_j_after  > threshold))
    pct_reduction = (n_high_before - n_high_after) / max(n_high_before, 1) * 100

    w = 0.4
    fig, ax = plt.subplots(figsize=figsize)

    bar_b = ax.bar(0, n_high_before, width=w, color=COLOR_BEFORE, alpha=0.85,
                   label=f"Before (n = {len(pathways_before)} pathways)", zorder=3)
    bar_a = ax.bar(0.5, n_high_after, width=w, color=COLOR_AFTER,  alpha=0.85,
                   label=f"After  (n = {len(pathways_after)} pathways)",  zorder=3)

    # Value labels above bars
    for bar, val in [(bar_b, n_high_before), (bar_a, n_high_after)]:
        ax.text(bar[0].get_x() + bar[0].get_width() / 2,
                val + n_high_before * 0.015,
                f"{val:,}", ha="center", va="bottom", fontsize=10, fontweight=500)

    ax.set_xticks([0, 0.5])
    ax.set_xticklabels(["Before", "After"], fontsize=11)
    ax.set_xlim(-0.35, 1.0)
    ax.set_ylabel(f"Pathways with a near-duplicate\n(max Jaccard > {threshold:.3f})", fontsize=10)
    ax.legend(fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylim(0, n_high_before * 1.18)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved redundancy reduction bars to {save_path}")
    return fig


def plot_redundancy_reduction_histogram(
    pathways_before: dict[str, set[str]],
    pathways_after: dict[str, set[str]],
    threshold: float = 0.3,
    save_path: str | Path | None = None,
    figsize: tuple = (6, 4),
    dpi: int = 300,
) -> plt.Figure:
    """
    Overlapping histograms of all pairwise Jaccard similarities, before vs after.
    x = Jaccard similarity between a pathway pair, y = number of pairs.
    Log y-scale is used because the distribution is heavily right-skewed
    (most pairs have J ≈ 0; the interesting redundant pairs are in the tail).
    """
    mat_before = _jaccard_matrix(pathways_before)
    mat_after  = _jaccard_matrix(pathways_after)
    np.fill_diagonal(mat_before, 0)
    np.fill_diagonal(mat_after,  0)
    vals_before = _upper_triangle(mat_before)
    vals_after  = _upper_triangle(mat_after)

    bins = np.linspace(0, 1, 50)

    fig, ax = plt.subplots(figsize=figsize)

    n_pairs_before = len(vals_before)
    n_pairs_after  = len(vals_after)
    ax.hist(vals_before, bins=bins, color=COLOR_MAP['pink'], alpha=0.65,
            label=f"Before  ({n_pairs_before:,} pairs)", zorder=2)
    ax.hist(vals_after,  bins=bins, color=COLOR_MAP['teal'],  alpha=0.65,
            label=f"After    ({n_pairs_after:,} pairs)",  zorder=3)

    ax.axvline(threshold, color="#AAAAAA", linestyle="--", linewidth=0.9, zorder=4)
    ax.text(threshold + 0.02, ax.get_ylim()[1] * 0.5,
            f"J = {threshold:.3f}", fontsize=7.5, color="#888888", va="top")

    ax.set_yscale("log")
    ax.set_xlabel("Jaccard similarity between pathway pairs", fontsize=10)
    ax.set_ylabel("Number of pathway pairs (log scale)", fontsize=10)
    ax.set_xlim(0, 1)
    ax.legend(fontsize=9, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved redundancy reduction histogram to {save_path}")
    return fig


def plot_redundancy_reduction_violin(
    pathways_before: dict[str, set[str]],
    pathways_after: dict[str, set[str]],
    threshold: float = 0.3,
    save_path: str | Path | None = None,
    figsize: tuple = (5, 4.5),
    dpi: int = 300,
) -> plt.Figure:
    """
    Violin + strip plot of per-pathway max Jaccard, before vs. after.
    Shows the full distribution shape including the outlier tail.
    Each dot is one pathway; the horizontal dashed line marks the
    near-duplicate threshold.
    """
    max_j_before = _max_jaccard_per_pathway(pathways_before)
    max_j_after  = _max_jaccard_per_pathway(pathways_after)

    df = pd.concat([
        pd.DataFrame({"Max Jaccard": max_j_before,
                      "Set": f"Before\n(n = {len(pathways_before)})"}),
        pd.DataFrame({"Max Jaccard": max_j_after,
                      "Set": f"After\n(n = {len(pathways_after)})"}),
    ])

    fig, ax = plt.subplots(figsize=figsize)

    sns.violinplot(data=df, x="Set", y="Max Jaccard", ax=ax,
                   palette=[COLOR_BEFORE, COLOR_AFTER],
                   inner=None, cut=0, linewidth=0.8, alpha=0.5)
    sns.stripplot(data=df, x="Set", y="Max Jaccard", ax=ax,
                  palette=[COLOR_BEFORE, COLOR_AFTER],
                  size=2.5, alpha=0.45, jitter=0.12, zorder=3)

    ax.axhline(threshold, color="#AAAAAA", linestyle="--", linewidth=0.9, zorder=4)
    ax.text(1.52, threshold + 0.01, f"J = {threshold}", fontsize=7.5,
            color="#888888", va="bottom")

    ax.set_xlabel("")
    ax.set_ylabel("Highest Jaccard similarity with any other pathway", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Saved redundancy reduction violin to {save_path}")
    return fig


if __name__ == '__main__':

    target_gene_coverage = 0.95

    # Load pathway metadata
    with open(KEGG_PATHWAY_METADATA_FILE, 'rb') as f:
        pathway_metadata = pickle.load(f)

    pathways = {pid: set(d["genes_ids"]) for pid, d in pathway_metadata.items()}

    print(f"Filtering by pathway size, number of pathways before: {len(pathway_metadata)}")
    for pid, d in list(pathway_metadata.items()):
        genes = d["genes_ids"]
        pathway_size = len(genes)
        if pathway_size > MAX_PATHWAY_SIZE or pathway_size < MIN_PATHWAY_SIZE:
            pathway_metadata.pop(pid)
    print(f"Finished filtering by size, number of pathways after: {len(pathway_metadata)}")

    # print("Filtering by categories...")
    # # Fetch the KEGG pathway BRITE hierarchy using the Kegg API function 
    # brite = KeggApi.fetch_kegg_pathway_brite(KEGG_BRITE_JSON_FILE)

    # remove the ids from the metadata dict
    for pid in EXCLUDE_KEGG_IDS:
        if pid in pathway_metadata.keys():
            pathway_metadata.pop(pid)

    filtered = {pid: set(d["genes_ids"]) for pid, d in pathway_metadata.items()}
    overlap_before = compute_jaccard_overlap_score(filtered)

    print(f"Finished filtering by categories, number of pathways after: {len(pathway_metadata)}")

    print("Filtering using hitting set cover algorithm...")

    # run set cover algorithm

    consensus_s2_csv_file = pjoin(FIGURES_P, "consensus/Table_S2.csv")
    consensus_s2_df = pd.read_csv(consensus_s2_csv_file)
    consensus_pathways = set()

    for pathway in consensus_s2_df["Pathway"].unique():
        if not pathway or pathway not in s2_pathway_to_hsa.keys():
            continue
        pathway_ids = s2_pathway_to_hsa[pathway]
        if not pathway_ids:
            continue
        consensus_pathways |= set([pid for pid in pathway_ids if pid in filtered.keys()])

    # print(f"Defined {len(consensus_pathways)} consensus pathways using Table S2.")

    with open(pjoin(KEGG_P, "cancer_hallmark_kegg_pathways.csv")) as f:
        for row in csv.DictReader(f):
            consensus_pathways.add(row["kegg_id"])

    print(f"Defined {len(consensus_pathways)} consensus pathways using cancer hallmark genes as well.")

    cover_set, omitted_info = hitting_set_cover_with_provenance(pathway_metadata, consensus_pathways=consensus_pathways, gene_coverage=target_gene_coverage)
    save_omitted_pathways_report_csv(omitted_info, pjoin(PATHWAY_FILTERING_P, f"omitted_pathways_info_{target_gene_coverage}_coverage.csv"))
    save_omitted_genes_report_csv(filtered, cover_set, omitted_info, pjoin(PATHWAY_FILTERING_P, f"omitted_genes_{target_gene_coverage}_coverage.csv"))

    reduced_metadata = {pid: d for pid ,d in pathway_metadata.items() if pid in cover_set}

    print(f"Finished filtering by hitting set cover algorithm, number of pathways after: {len(reduced_metadata)}")

    # save updated metadata to pickle
    with open(FILTERED_KEGG_PATHWAY_METADATA_FILE, 'wb') as f:
        pickle.dump(reduced_metadata, f)
    
    print(f"Updated pathway metadata dictionary saved to {FILTERED_KEGG_PATHWAY_METADATA_FILE}.")

    print("Plotting results...")

    reduced = {pid: set(d["genes_ids"]) for pid, d in reduced_metadata.items()}
    overlap_after = compute_jaccard_overlap_score(reduced)

    universe_before = set()
    for g in filtered.values():
        universe_before |= g
    universe_after = set()
    for g in reduced.values():
        universe_after |= g
    actual_coverage = len(universe_after) / len(universe_before) if universe_before else 0

    # Data-driven redundancy threshold: mean + 1 std of pairwise Jaccard
    # (same logic as the cancer co-overlap analysis — avoids arbitrary cutoffs)
    mat_filtered = _jaccard_matrix(filtered)
    mat_reduced = _jaccard_matrix(reduced)
    np.fill_diagonal(mat_filtered, 0)
    np.fill_diagonal(mat_reduced, 0)
    vals_before = _upper_triangle(mat_filtered)
    vals_after = _upper_triangle(mat_reduced)
    redundancy_threshold = float(np.percentile(vals_before, 99))
    print(f"Redundancy threshold (99th percentile of pairwise Jaccard): {redundancy_threshold:.4f}")

    n_high_before = int(np.sum(vals_before > redundancy_threshold))
    n_high_after = int(np.sum(vals_after > redundancy_threshold))
    high_pair_reduction_pct = round(
        (n_high_before - n_high_after) / max(n_high_before, 1) * 100, 1
    )

    stats = {
        "original_pathways": len(pathways),
        "after_prefilter": len(filtered),
        "after_set_cover": len(reduced),
        "pathways_removed": len(filtered) - len(reduced),
        "mean_jaccard_before": round(overlap_before, 4),
        "mean_jaccard_after": round(overlap_after, 4),
        "mean_jaccard_reduction_pct": round(
            (overlap_before - overlap_after) / max(overlap_before, 1e-9) * 100, 1
        ),
        "high_overlap_pairs_before": n_high_before,
        "high_overlap_pairs_after": n_high_after,
        "high_overlap_pairs_reduction_pct": high_pair_reduction_pct,
        "genes_before": len(universe_before),
        "genes_after": len(universe_after),
        "gene_coverage_achieved": round(actual_coverage * 100, 1),
        "gene_coverage_target": target_gene_coverage * 100,
    }
    print(
        f"Mean Jaccard — before: {overlap_before:.4f}, after: {overlap_after:.4f} "
        f"(reduction: {stats['mean_jaccard_reduction_pct']}%)\n"
        f"Pairs with J > {redundancy_threshold:.4f} — before: {n_high_before:,}, after: {n_high_after:,} "
        f"(reduction: {high_pair_reduction_pct}%)"
    )

    # ---- Cancer co-overlap analysis ----
    print("Finding non-cancer pathways co-overlapping with cancer pathways...")
    cancer_overlap_df, jaccard_threshold = find_cancer_overlapping_pathways(
        reduced, reduced_metadata, consensus_pathways, n_std=1.0,
    )
    cancer_overlap_csv = pjoin(PATHWAY_FILTERING_P, "cancer_cooverlapping_pathways.csv")
    cancer_overlap_df.to_csv(cancer_overlap_csv, index=False)
    print(f"Saved cancer co-overlapping pathways to {cancer_overlap_csv}")

    gc = target_gene_coverage
    plot_jaccard_heatmap(
        filtered, label="Before",
        save_path=pjoin(PATHWAY_FILTERING_P, f"jaccard_heatmap_before_{gc}_coverage.png"),
    )
    plot_jaccard_heatmap(
        reduced, label="After",
        save_path=pjoin(PATHWAY_FILTERING_P, f"jaccard_heatmap_after_{gc}_coverage.png"),
    )
    plot_redundancy_reduction_bars(
        filtered, reduced, threshold=redundancy_threshold,
        save_path=pjoin(PATHWAY_FILTERING_P, f"redundancy_reduction_bars_{gc}_coverage.png"),
    )
    plot_redundancy_reduction_histogram(
        filtered, reduced, threshold=redundancy_threshold,
        save_path=pjoin(PATHWAY_FILTERING_P, f"redundancy_reduction_histogram_{gc}_coverage.png"),
    )
    plot_redundancy_reduction_violin(
        filtered, reduced, threshold=redundancy_threshold,
        save_path=pjoin(PATHWAY_FILTERING_P, f"redundancy_reduction_violin_{gc}_coverage.png"),
    )

    plot_pathway_sizes(
        pathways, reduced,
        save_path=pjoin(PATHWAY_FILTERING_P, f"pathway_sizes_{gc}_coverage.png"),
    )
    if not cancer_overlap_df.empty:
        plot_cancer_overlapping_pathways(
            cancer_overlap_df, jaccard_threshold,
            save_path=pjoin(PATHWAY_FILTERING_P, "cancer_cooverlapping_pathways.png"),
        )
