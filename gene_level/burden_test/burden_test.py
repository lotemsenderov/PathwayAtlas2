"""Compare gene-level CAMEL scores with dNdScv missense burden.

Run from any directory with Python. The script uses the existing per-cohort
CAMEL and TCGA MC3 dNdScv result tables and writes the matched rows, overlap
counts, and figures to outputs/ beside the script.

Matching uses unambiguous gene symbols within each cohort. The original
q-values retain their respective multiple-testing correction. As in the
pathway comparison, CAMEL significance is q < 0.05 and burden significance
is q < 0.01. A burden hit also needs missense dN/dS > 1 for enrichment.
Cohort names align the tables, while sample and mutation counts can differ
between the two inputs.
"""

import argparse
from pathlib import Path
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import COLOR_MAP
from gene_level.delta_means_violins.plot_msk_delta_means import mark_msk_genes

CAMEL_RESULTS = PROJECT_ROOT / "results" / "gene_level_results"
DNDSCV_RESULTS = PROJECT_ROOT / "results" / "dndscv"
DEFAULT_OUTPUT = HERE / "outputs"
CAMEL_SUFFIX = "_gene_distances.csv"
CAMEL_CUTOFF = 0.05
BURDEN_CUTOFF = 0.01
CLASSES = ["Both", "CAMEL only", "Burden only", "Neither"]
CLASS_COLORS = [COLOR_MAP[key] for key in ("significant", "pink", "non-significant", "grey")]

MSK_COLORS = {
    "CAMEL only": "#B63C4C",
    "Both": "#176B63",
    "Burden only": "#AA6600",
    "Neither": "#586982",
}


def unambiguous_genes(frame, symbol_column):
    symbols = frame[symbol_column].str.strip().str.upper()
    valid = symbols.notna() & symbols.ne("") & ~symbols.duplicated(keep=False)
    return frame.loc[valid].assign(symbol=symbols[valid])


def compare_cohort(camel_path, dndscv_path):
    camel = pd.read_csv(
        camel_path,
        usecols=lambda col: col in {
            "gene_id", "gene_name", "num_mutations", "delta_means", "p_value", "q_value"
        },
        dtype={"gene_name": "string"},
    )
    dndscv = pd.read_csv(
        dndscv_path, usecols=["gene_name", "n_syn", "n_mis", "wmis_cv", "pmis_cv", "qmis_cv"],
        dtype={"gene_name": "string"},
    ).rename(columns={"gene_name": "dndscv_gene_name"})
    # The existing FDR step can leave cohort files without a q-value column.
    if camel.empty or "q_value" not in camel:
        return camel.iloc[:0], len(camel), len(dndscv)
    camel_genes = unambiguous_genes(camel, "gene_name")
    burden_genes = unambiguous_genes(dndscv, "dndscv_gene_name")
    matched = camel_genes.merge(burden_genes, on="symbol", validate="one_to_one")
    matched = matched.loc[
        matched["q_value"].between(0, 1)
        & matched["qmis_cv"].between(0, 1)
        & np.isfinite(matched["delta_means"])
        & np.isfinite(matched["wmis_cv"])
    ].copy()
    matched.insert(0, "cancer", dndscv_path.stem)
    camel_sig = matched["q_value"].lt(CAMEL_CUTOFF)
    burden_sig = matched["qmis_cv"].lt(BURDEN_CUTOFF) & matched["wmis_cv"].gt(1)
    matched["significance"] = pd.Categorical(
        np.select(
            [camel_sig & burden_sig, camel_sig, burden_sig],
            CLASSES[:3], default=CLASSES[3],
        ),
        categories=CLASSES,
    )
    return matched, len(camel), len(dndscv)


def log_fdr(q_values):
    # Show reported zeros above the strongest finite result on that axis.
    nonzero = q_values.where(q_values.gt(0))
    scores = -np.log10(nonzero)
    highest = np.ceil(scores.max()) + 1 if scores.notna().any() else 1
    return scores.fillna(highest)


def draw_scatter(ax, genes, title):
    x = log_fdr(genes["q_value"])
    y = log_fdr(genes["qmis_cv"])
    zero = genes["q_value"].eq(0) | genes["qmis_cv"].eq(0)
    for positive, color in [
        (False, COLOR_MAP["benign"]),
        (True, COLOR_MAP["pathogenic"]),
    ]:
        subset = genes["delta_means"].gt(0).eq(positive)
        for marker, mask in [("o", subset & ~zero), ("^", subset & zero)]:
            ax.scatter(x[mask], y[mask], c=color, s=12, marker=marker, alpha=0.45,
                       linewidths=0, rasterized=True)

    ax.axvline(-np.log10(CAMEL_CUTOFF), color="0.5", linestyle="--", linewidth=0.8)
    ax.axhline(-np.log10(BURDEN_CUTOFF), color="0.5", linestyle="--", linewidth=0.8)
    counts = genes["significance"].value_counts()
    ax.text(
        0.98, 0.96, "\n".join(f"{label}: {counts[label]:,}" for label in CLASSES[:3]),
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "alpha": 0.9, "ec": "0.8"},
    )
    ax.set_title(f"{title} (n={len(genes):,})")
    ax.spines[["top", "right"]].set_visible(False)


def save_figure(fig, output_stem):
    for suffix in (".png", ".pdf"):
        fig.savefig(output_stem.with_suffix(suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(genes, cohorts, output_stem):
    panel = len(cohorts) > 1
    ncols = 3 if panel else 1
    nrows = (len(cohorts) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols + 2, 4.4 * nrows + 1))
    axes = np.atleast_1d(axes).ravel()
    for ax, cohort in zip(axes, cohorts):
        title = "Pan-cancer" if cohort == "pan_cancer" else cohort.upper().replace("_", " ")
        draw_scatter(ax, genes.loc[genes["cancer"].eq(cohort)], title)
    for ax in axes[len(cohorts):]:
        ax.set_visible(False)

    fig.supxlabel(r"CAMEL $-\log_{10}(\mathrm{FDR})$", y=0.102)
    fig.supylabel(r"dNdScv missense $-\log_{10}(\mathrm{FDR})$")
    handles = [
        Line2D([], [], marker="o", color=COLOR_MAP["pathogenic"], linestyle="none", label="Δμ > 0"),
        Line2D([], [], marker="o", color=COLOR_MAP["benign"], linestyle="none", label="Δμ ≤ 0"),
    ]
    plotted = genes.loc[genes["cancer"].isin(cohorts)]
    if plotted[["q_value", "qmis_cv"]].eq(0).any().any():
        handles.append(Line2D([], [], marker="^", color="0.4", linestyle="none",
                              label="Reported FDR of 0, shown above finite scores"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, 0.035), frameon=False)
    cutoff_label = f"CAMEL q < {CAMEL_CUTOFF:g}  ·  dNdScv q < {BURDEN_CUTOFF:g} and missense dN/dS > 1"
    fig.text(0.5, 0.018, cutoff_label, ha="center", fontsize=9)
    fig.tight_layout(rect=(0.035, 0.13, 1, 1))
    save_figure(fig, output_stem)


def plot_delta_by_class(pan, output_stem):
    fig, ax = plt.subplots(figsize=(7, 5))
    labels = []
    for position, (label, color) in enumerate(zip(CLASSES, CLASS_COLORS)):
        values = pan.loc[pan["significance"].eq(label), "delta_means"]
        labels.append(f"{label}\n(n={len(values):,})")
        if values.nunique() > 1:
            parts = ax.violinplot(values, positions=[position], widths=0.7,
                                  showmedians=True, showextrema=False)
            parts["bodies"][0].set(facecolor=color, edgecolor=color, alpha=0.55)
            parts["cmedians"].set_color("black")
        elif not values.empty:
            ax.scatter(position, values.iloc[0], color=color)
    ax.axhline(0, color="0.5", linestyle="--", linewidth=0.8)
    ax.set(xticks=range(len(CLASSES)), xticklabels=labels,
           ylabel=r"CAMEL $\Delta\mu$", title="Pan-cancer gene effects by significance")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, output_stem)


def plot_msk_burden(pan, output_stem):
    """Show all matched genes and count the MSK-listed hits in each class."""
    fig, (scatter, bars) = plt.subplots(
        1, 2, figsize=(12, 5.4), width_ratios=(2.1, 1), layout="constrained"
    )
    scores = log_fdr(pan["qmis_cv"])
    msk = pan.loc[pan["msk_listed"]]
    other = pan.loc[~pan["msk_listed"]]
    scatter.scatter(other["delta_means"], scores.loc[other.index], color="#B5BCC3",
                    s=9, alpha=0.24, linewidths=0, rasterized=True, label="Other genes")

    counts = msk["significance"].value_counts()
    for label in ["Neither", "Burden only", "Both", "CAMEL only"]:
        group = msk.loc[msk["significance"].eq(label)]
        size = 15 if label == "Neither" else 30
        scatter.scatter(group["delta_means"], scores.loc[group.index], s=size,
                        color=MSK_COLORS[label], alpha=0.72, edgecolors="white",
                        linewidths=0.25, rasterized=True)
    scatter.axvline(0, color="0.55", linewidth=0.8, linestyle=":")
    burden_line = -np.log10(BURDEN_CUTOFF)
    scatter.axhline(burden_line, color="0.35", linewidth=0.9, linestyle="--")
    scatter.text(0.99, burden_line + 0.3, f"dNdScv q = {BURDEN_CUTOFF:g} ",
                 transform=scatter.get_yaxis_transform(), ha="right", va="bottom",
                 color="0.3", fontsize=9)
    scatter.set(
        xlabel=r"CAMEL effect ($\Delta\mu$)",
        ylabel=r"dNdScv missense $-\log_{10}(\mathrm{FDR})$",
        title=f"Pan-cancer comparison ({len(pan):,} genes tested by both methods)",
    )
    scatter.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="none", color=color, label=label)
            for label, color in [
                ("MSK · CAMEL only", MSK_COLORS["CAMEL only"]),
                ("MSK · Both", MSK_COLORS["Both"]),
                ("MSK · Burden only", MSK_COLORS["Burden only"]),
                ("MSK · Neither", MSK_COLORS["Neither"]),
                ("Other genes", "#B5BCC3"),
            ]
        ],
        loc="upper left", fontsize=8.5, framealpha=0.95,
    )

    hit_labels = ["CAMEL only", "Both", "Burden only"]
    hits = [counts[label] for label in hit_labels]
    positions = range(len(hit_labels))
    bars.barh(positions, hits, color=[MSK_COLORS[label] for label in hit_labels], height=0.52)
    for y, n in zip(positions, hits):
        bars.annotate(f"{n:,}", (n, y), xytext=(6, 0), textcoords="offset points", va="center")
    bars.set(yticks=positions, yticklabels=hit_labels, xlim=(0, max(hits + [1]) * 1.20),
             xlabel="Number of MSK-listed genes")
    bars.invert_yaxis()
    bars.set_title(f"{len(msk):,} matched MSK-listed genes\n"
                   f"{counts['Neither']:,} met neither cutoff")
    for ax in (scatter, bars):
        ax.spines[["top", "right"]].set_visible(False)
    caption = f"CAMEL q < {CAMEL_CUTOFF:g}  ·  dNdScv q < {BURDEN_CUTOFF:g} and missense dN/dS > 1"
    if pan["qmis_cv"].eq(0).any():
        caption += "\nReported dNdScv q = 0 is shown above finite scores."
    fig.supxlabel(caption, fontsize=10)
    save_figure(fig, output_stem)


def plot_msk_camel_only_examples(pan, output_stem):
    """Compare the two q-values for MSK-listed CAMEL-only genes with the largest positive effects."""
    missed = pan.loc[pan["msk_listed"] & pan["significance"].eq("CAMEL only")]
    positive = missed.loc[missed["delta_means"].gt(0)]
    examples = positive.sort_values(["delta_means", "q_value", "symbol"],
                                    ascending=[False, True, True]).head(8)
    if examples.empty:
        return

    fig, ax = plt.subplots(figsize=(8.2, 4.8), layout="constrained")
    positions = np.arange(len(examples))
    camel = log_fdr(examples["q_value"])
    burden = log_fdr(examples["qmis_cv"])
    ax.hlines(positions, np.minimum(camel, burden), np.maximum(camel, burden),
              color="#C6CCD3", linewidth=1.5)
    for scores, cutoff, color, label, marker in [
        (camel, CAMEL_CUTOFF, MSK_COLORS["CAMEL only"], "CAMEL", "o"),
        (burden, BURDEN_CUTOFF, MSK_COLORS["Burden only"], "dNdScv", "s"),
    ]:
        ax.axvline(-np.log10(cutoff), color=color, linewidth=1, linestyle="--", alpha=0.75)
        ax.scatter(scores, positions, color=color, s=42, marker=marker, zorder=3,
                   label=f"{label} (dashed line at q = {cutoff:g})")

    ax.set(yticks=positions, yticklabels=[
        f"{symbol}  (Δμ = {delta:.3f})"
        for symbol, delta in zip(examples["symbol"], examples["delta_means"])
    ], xlabel=r"$-\log_{10}(\mathrm{FDR})$", xlim=(-0.035, None),
        title=f"Largest positive Δμ among MSK-listed CAMEL-only genes (n={len(examples)})")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=9)
    fig.suptitle(
        f"Pan-cancer · {len(positive):,} of {len(missed):,} MSK-listed CAMEL-only genes had Δμ > 0",
        fontsize=11,
    )
    save_figure(fig, output_stem)


def plot_msk_fdr_scatter(pan, output_stem):
    """Compare the two gene-level FDRs, highlighting MSK-listed genes."""
    fig, ax = plt.subplots(figsize=(7.8, 5.8))
    x = log_fdr(pan["q_value"])
    y = log_fdr(pan["qmis_cv"])
    msk = pan["msk_listed"]

    ax.scatter(
        x[~msk], y[~msk], s=12, color="#383D43", alpha=0.40,
        linewidths=0, rasterized=True, label=f"Other genes (n={(~msk).sum():,})",
    )
    ax.scatter(
        x[msk], y[msk], s=22, color="#2475B5", alpha=0.82,
        edgecolors="white", linewidths=0.25, rasterized=True,
        label=f"MSK-listed genes (n={msk.sum():,})",
    )
    ax.set(
        xlabel=r"CAMEL $-\log_{10}(\mathrm{FDR}(p\mathrm{-value}))$",
        ylabel=r"dNdScv missense $-\log_{10}(\mathrm{FDR}(p\mathrm{-value}))$",
        title="Pan-cancer gene-level FDR comparison",
    )
    threshold = -np.log10(0.05)
    guide_style = {"color": "#565C63", "linestyle": "--", "linewidth": 1, "zorder": 1.5}
    ax.axvline(threshold, **guide_style)
    ax.axhline(threshold, **guide_style)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color="#E7EAED", linewidth=0.7)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", frameon=False)

    if pan[["q_value", "qmis_cv"]].eq(0).any().any():
        fig.text(0.5, 0.025, "Reported FDRs of zero are shown above finite scores.",
                 ha="center", fontsize=9, color="0.35")
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    else:
        fig.tight_layout()
    save_figure(fig, output_stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    comparisons = []
    summaries = []
    for dndscv_path in sorted(DNDSCV_RESULTS.glob("*.csv")):
        cancer = dndscv_path.stem
        camel_path = CAMEL_RESULTS / f"{cancer}{CAMEL_SUFFIX}"
        if not camel_path.is_file():
            continue
        matched, n_camel, n_dndscv = compare_cohort(camel_path, dndscv_path)
        counts = matched["significance"].value_counts() if len(matched) else {}
        summaries.append({
            "cancer": cancer, "camel_rows": n_camel, "dndscv_rows": n_dndscv,
            "matched_tested": len(matched),
            **{label.lower().replace(" ", "_"): int(counts.get(label, 0)) for label in CLASSES},
        })
        if len(matched):
            comparisons.append(matched)

    if not comparisons:
        parser.error("No comparable CAMEL and dNdScv gene results were found.")

    combined = pd.concat(comparisons, ignore_index=True)
    combined["msk_listed"] = mark_msk_genes(combined)
    summary = pd.DataFrame(summaries)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output_dir / "burden_results.csv", index=False)
    summary.to_csv(args.output_dir / "cohort_summary.csv", index=False)
    print(summary.to_string(index=False))

    pan = combined.loc[combined["cancer"].eq("pan_cancer")]
    if not pan.empty:
        plot_scatter(pan, ["pan_cancer"], args.output_dir / "scatter_pan_cancer")
        plot_delta_by_class(pan, args.output_dir / "delta_by_class_pan_cancer")
        plot_msk_burden(pan, args.output_dir / "pan_cancer_msk_burden_comparison")
        plot_msk_fdr_scatter(pan, args.output_dir / "pan_cancer_msk_fdr_scatter")
        plot_msk_camel_only_examples(pan, args.output_dir / "pan_cancer_msk_camel_only_examples")

    individual = summary.loc[summary["cancer"].ne("pan_cancer") & summary["matched_tested"].gt(0)]
    top9 = individual.assign(camel_significant=individual["both"] + individual["camel_only"])
    top9 = top9.nlargest(9, "camel_significant")["cancer"].tolist()
    if top9:
        plot_scatter(combined, top9, args.output_dir / "scatter_panel_top9")
    print(f"Saved gene burden comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
