"""Plot pan-cancer delta means for gene pairs reported as co-occurring in Table 5."""

import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adjustText import adjust_text
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from pair_level.pair_interactions.pair_interactions import PPI, canonical_accession, map_accessions

RESULTS = ROOT / "results" / "gene_level_results" / "pan_cancer_gene_distances.csv"
TABLE = HERE / "Lyer_supp_table_5.csv"
SAME_SIGN = "#E7EFF5"
OPPOSITE_SIGN = "#F6EFE5"
OTHER = "#59656b"
INTACT = "#9e2759"


def load_pairs(table_path, results):
    table = pd.read_csv(table_path, usecols=["SFE_1", "SFE_2", "type"], dtype="string")
    cooccurring = table.loc[table["type"].str.strip().str.upper().eq("CO"), ["SFE_1", "SFE_2"]]
    cooccurring = cooccurring.apply(lambda column: column.str.strip().str.upper())
    cooccurring = cooccurring.replace("", pd.NA).dropna()
    # A pair reported in multiple cohorts still contributes one point.
    pairs = pd.DataFrame(
        np.sort(cooccurring.to_numpy(), axis=1), columns=["gene_a", "gene_b"],
    ).drop_duplicates()

    symbols = results["gene_name"].astype("string").str.strip().str.upper().replace("", pd.NA)
    unique = symbols.notna() & ~symbols.duplicated(keep=False)
    genes = results.loc[unique].assign(symbol=symbols[unique]).set_index("symbol")
    genes["delta_means"] = pd.to_numeric(genes["delta_means"], errors="coerce")
    genes = genes.loc[np.isfinite(genes["delta_means"])]

    for side in ("a", "b"):
        symbols = pairs[f"gene_{side}"]
        pairs[f"delta_{side}"] = symbols.map(genes["delta_means"])
        pairs[f"id_{side}"] = symbols.map(genes["gene_id"])
    matched = pairs.dropna(subset=["delta_a", "delta_b"]).copy()
    missing = set(pairs["gene_a"]).union(pairs["gene_b"]).difference(genes.index)
    return matched, len(pairs), sorted(missing)


def intact_matches(pairs, gene_ids, ppi_path):
    ppi = pd.read_csv(ppi_path, usecols=["uniprot_a", "uniprot_b"]).dropna()
    ppi = ppi.map(canonical_accession)
    accessions = set(ppi["uniprot_a"]).union(ppi["uniprot_b"])
    gene_by_accession = map_accessions(gene_ids.dropna().unique(), accessions)
    mapped = ppi.apply(lambda column: column.map(gene_by_accession)).dropna()
    intact_pairs = {frozenset(pair) for pair in mapped.itertuples(index=False, name=None)}
    return pairs[["id_a", "id_b"]].apply(lambda pair: frozenset(pair) in intact_pairs, axis=1)


def annotate_interactions(ax, pairs):
    if pairs.empty:
        return

    fig = ax.figure
    fig.canvas.draw()
    fig.set_layout_engine("none")
    labels = [
        ax.text(
            row.delta_a, row.delta_b, f"{row.gene_a}-{row.gene_b}",
            fontsize=7, color="#621c3a", ha="center", va="center", zorder=6,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white",
                  "edgecolor": "none", "alpha": 0.87},
        )
        for row in pairs.itertuples(index=False)
    ]
    _, leaders = adjust_text(
        labels,
        x=pairs["delta_a"].to_numpy(), y=pairs["delta_b"].to_numpy(),
        ax=ax, avoid_self=False, expand=(1.12, 1.35), iter_lim=300,
        force_pull=(0.035, 0.035), min_arrow_len=2,
        arrowprops={"arrowstyle": "-", "color": INTACT, "linewidth": 0.55, "alpha": 0.78,
                    "shrinkA": 1, "shrinkB": 2.5},
    )
    for leader in leaders:
        leader.set_zorder(5)


def draw_scatter(pairs, output_stem):
    delta = pairs[["delta_a", "delta_b"]].to_numpy()
    interacting = pairs["intact_match"].to_numpy()
    low = min(delta.min(), 0)
    high = max(delta.max(), 0)
    padding = (high - low) * 0.045 or 0.01
    low, high = low - padding, high + padding

    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.titlesize": 10}):
        fig, ax = plt.subplots(figsize=(155 / 25.4, 150 / 25.4), layout="constrained")
        for left, right, bottom, top, color in (
            (0, high, 0, high, SAME_SIGN),
            (low, 0, low, 0, SAME_SIGN),
            (low, 0, 0, high, OPPOSITE_SIGN),
            (0, high, low, 0, OPPOSITE_SIGN),
        ):
            ax.add_patch(Rectangle((left, bottom), right - left, top - bottom,
                                   facecolor=color, edgecolor="none", zorder=0))

        ax.axhline(0, color="#526064", linewidth=0.8)
        ax.axvline(0, color="#526064", linewidth=0.8)
        ax.scatter(delta[~interacting, 0], delta[~interacting, 1], s=9, color=OTHER,
                   alpha=0.63, linewidths=0, zorder=3)
        ax.scatter(delta[interacting, 0], delta[interacting, 1], s=16, color=INTACT,
                   edgecolors="white", linewidths=0.35, zorder=4)
        ax.set(
            xlim=(low, high), ylim=(low, high), aspect="equal",
            xlabel="First gene Δμ", ylabel="Second gene Δμ",
            title=f"Lyer et al. co-occurring gene pairs (n={len(pairs):,})",
        )
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=7))
        ax.spines[["top", "right"]].set_visible(False)
        fig.legend(
            handles=[
                Patch(facecolor=SAME_SIGN, label="Same signs – co-occurrence"),
                Line2D([], [], marker="o", linestyle="none", color=OTHER, markersize=4,
                       label=f"No matched IntAct record (n={(~interacting).sum():,})"),
                Patch(facecolor=OPPOSITE_SIGN, label="Opposite signs – ME"),
                Line2D([], [], marker="o", linestyle="none", color=INTACT, markersize=5,
                       label=f"IntAct match (n={interacting.sum():,})"),
            ],
            loc="outside lower center", ncols=2, frameon=False, fontsize=8,
        )

        annotate_interactions(ax, pairs.loc[interacting])
        for extension in (".png", ".pdf"):
            fig.savefig(output_stem.with_suffix(extension), dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--ppi", type=Path, default=PPI)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()

    results = pd.read_csv(args.results, usecols=["gene_id", "gene_name", "delta_means"])
    pairs, total, missing = load_pairs(args.table, results)
    if pairs.empty:
        parser.error("No co-occurring pairs have finite pan-cancer delta means for both genes.")

    pairs["intact_match"] = intact_matches(pairs, results["gene_id"], args.ppi)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    draw_scatter(pairs, args.output_dir / "pan_cancer_co_occurring_pairs_delta_means")
    print(f"Plotted {len(pairs):,} of {total:,} unique co-occurring pairs.")
    print(f"Highlighted {pairs['intact_match'].sum():,} pairs with a matched IntAct record.")
    if missing:
        print(f"Symbols without a unique finite pan-cancer delta mean: {', '.join(missing)}")


if __name__ == "__main__":
    main()
