"""
Pathway Mutation Burden Test vs PathwayAtlas
============================================
For each (cancer, pathway) pair, computes a Poisson mutation burden p-value
and compares it to the PathwayAtlas Wasserstein-distance q-value.

Burden test logic:
  - n_obs   = num_mutations in pathway P for cancer C (from PathwayAtlas results,
              which are themselves derived from data/cbio/cancer_mutations/)
  - bg_rate = sum(num_mutations) / sum(total_aa_length) across all pathways in C
              (double-counting of shared genes cancels in the ratio)
  - n_exp   = bg_rate × total_aa_length_P
  - p_burden = Poisson survival function: P(X ≥ n_obs | λ = n_exp)
  - BH FDR correction → q_burden

Scatter plots show how simple mutation count enrichment (burden) correlates with
the PathwayAtlas signal (pathogenicity distribution shift via Wasserstein distance).

Outputs (per cancer, plus pan-cancer):
  - scatter_{cancer}.png
  - burden_results.csv  (all burden q-values)
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.stats import poisson
from scipy.stats import false_discovery_control

from definitions import FILTERED_RESULTS_DISTANCES_P, FIGURES_P, COLOR_MAP, set_paper_palette

set_paper_palette()

OUT_DIR = Path(FIGURES_P) / "figure_03_validation" / "burden_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

Q_THRESH  = 0.05
MIN_N_OBS = 5      # skip pathways with too few mutations for meaningful test


# ── Burden test for one cancer ────────────────────────────────────────────────

def run_burden_test(cancer_name: str) -> pd.DataFrame | None:
    p = Path(FILTERED_RESULTS_DISTANCES_P) / f"{cancer_name}.csv"
    if not p.exists():
        return None

    df = pd.read_csv(p, on_bad_lines="skip")
    df.columns = df.columns.str.strip()
    df["num_mutations"]  = pd.to_numeric(df["num_mutations"],  errors="coerce")
    df["total_aa_length"]= pd.to_numeric(df["total_aa_length"],errors="coerce")
    df["delta_means"]    = pd.to_numeric(df["delta_means"],    errors="coerce")
    df["q_value"]        = pd.to_numeric(df["q_value"],        errors="coerce")
    df = df.dropna(subset=["num_mutations", "total_aa_length", "delta_means", "q_value"])
    df = df[df["total_aa_length"] > 0]
    if df.empty:
        return None

    # Global background mutation rate (double-counting cancels in ratio)
    bg_rate = df["num_mutations"].sum() / df["total_aa_length"].sum()
    df["n_exp"] = bg_rate * df["total_aa_length"]
    df["n_obs"] = df["num_mutations"]

    # Poisson survival function — P(X ≥ n_obs | lambda = n_exp)
    df["p_burden"] = df.apply(
        lambda r: float(poisson.sf(int(r["n_obs"]) - 1, r["n_exp"]))
        if r["n_obs"] >= MIN_N_OBS else np.nan,
        axis=1,
    )

    # BH FDR correction over non-NaN p-values
    mask = df["p_burden"].notna()
    if mask.sum() > 0:
        df.loc[mask, "q_burden"] = false_discovery_control(df.loc[mask, "p_burden"])
    df["q_burden"] = df.get("q_burden", np.nan)
    df["cancer"] = cancer_name

    return df[["cancer", "pathway", "pathway_name", "delta_means", "q_value",
               "n_obs", "n_exp", "p_burden", "q_burden"]]


# ── Plot scatter for one cancer ───────────────────────────────────────────────

def _delta_color(delta: float) -> str:
    if delta > 0:
        return COLOR_MAP.get("pathogenic", "#c0392b")
    return COLOR_MAP.get("benign", "#2980b9")


def plot_scatter(df: pd.DataFrame, cancer_name: str, ax: plt.Axes | None = None):
    plot_df = df.dropna(subset=["q_value", "q_burden"]).copy()
    if plot_df.empty:
        return

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 6))

    x = -np.log10(plot_df["q_value"].clip(lower=1e-300))
    y = -np.log10(plot_df["q_burden"].clip(lower=1e-300))
    colors = plot_df["delta_means"].apply(_delta_color)

    ax.scatter(x, y, c=colors, s=40, alpha=0.7, linewidths=0.3, edgecolors="white")

    # Threshold lines
    thresh = -np.log10(Q_THRESH)
    ax.axvline(thresh, color="#888888", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.axhline(thresh, color="#888888", linewidth=0.8, linestyle="--", alpha=0.6)

    # Pearson correlation
    finite_mask = np.isfinite(x) & np.isfinite(y)
    if finite_mask.sum() > 5:
        r = np.corrcoef(x[finite_mask], y[finite_mask])[0, 1]
        ax.text(0.97, 0.04, f"r = {r:.2f}", transform=ax.transAxes,
                fontsize=9, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85, ec="#CCCCCC"))

    # Quadrant annotations
    n_both = ((x > thresh) & (y > thresh)).sum()
    n_atlas_only = ((x > thresh) & (y <= thresh)).sum()
    n_burden_only = ((x <= thresh) & (y > thresh)).sum()
    ax.text(0.97, 0.97,
            f"Both sig: {n_both}\nAtlas only: {n_atlas_only}\nBurden only: {n_burden_only}",
            transform=ax.transAxes, fontsize=7.5, ha="right", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.80, ec="#CCCCCC"))

    # Label top 8 by combined rank
    plot_df["_rank"] = (x + y).values
    top = plot_df.nlargest(8, "_rank")
    for _, row in top.iterrows():
        xi = float(-np.log10(max(row["q_value"], 1e-300)))
        yi = float(-np.log10(max(row["q_burden"], 1e-300)))
        name = str(row.get("pathway_name", row["pathway"]))
        name = name.split(" - Homo")[0][:35]
        ax.annotate(name, xy=(xi, yi), xytext=(xi + 0.15, yi + 0.15),
                    fontsize=6.5, alpha=0.85,
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5))

    ax.set_xlabel("PathwayAtlas  −log₁₀(q)", fontsize=10)
    ax.set_ylabel("Mutation Burden  −log₁₀(q)", fontsize=10)
    ax.set_title(cancer_name, fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)

    import matplotlib.patches as mpatches
    legend_patches = [
        mpatches.Patch(color=COLOR_MAP.get("pathogenic", "#c0392b"), label="Pathogenic (Δμ>0)"),
        mpatches.Patch(color=COLOR_MAP.get("benign", "#2980b9"),     label="Benign (Δμ<0)"),
    ]
    ax.legend(handles=legend_patches, fontsize=8, loc="lower right", framealpha=0.85)

    if standalone:
        fig.tight_layout()
        out = OUT_DIR / f"scatter_{cancer_name}.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Find all available cancers
    result_files = sorted(glob.glob(str(Path(FILTERED_RESULTS_DISTANCES_P) / "*.csv")))
    cancers = [Path(f).stem for f in result_files]
    print(f"Found {len(cancers)} cancer types")

    all_results = []
    for cancer in cancers:
        df = run_burden_test(cancer)
        if df is not None:
            all_results.append(df)
            print(f"  {cancer}: {len(df)} pathways tested")

    if not all_results:
        print("No results produced.")
        return

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(OUT_DIR / "burden_results.csv", index=False)
    print(f"\nSaved burden results → {OUT_DIR / 'burden_results.csv'}")

    # Plot pan-cancer (largest standalone plot)
    print("\nPlotting pan-cancer scatter…")
    pan = combined[combined["cancer"] == "pan_cancer"].copy()
    if not pan.empty:
        plot_scatter(pan, "pan_cancer")

    # Panel plot: top 9 cancers by number of significant pathways (excluding pan_cancer)
    indiv = combined[combined["cancer"] != "pan_cancer"].copy()
    top_cancers = (
        indiv[indiv["q_value"] < Q_THRESH]
        .groupby("cancer").size()
        .nlargest(9).index.tolist()
    )

    if top_cancers:
        print(f"Plotting panel for: {top_cancers}")
        fig, axes = plt.subplots(3, 3, figsize=(16, 14))
        axes_flat = axes.flatten()
        for ax in axes_flat:
            ax.set_visible(False)
        for i, cancer in enumerate(top_cancers):
            ax = axes_flat[i]
            ax.set_visible(True)
            sub = indiv[indiv["cancer"] == cancer]
            plot_scatter(sub, cancer, ax=ax)
        fig.suptitle(
            "PathwayAtlas Signal vs Mutation Burden Test\n"
            "(top 9 cancers by number of significant PathwayAtlas pathways)",
            fontsize=13, fontweight="bold",
        )
        fig.tight_layout()
        out_panel = OUT_DIR / "scatter_panel_top9.png"
        fig.savefig(out_panel, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {out_panel}")

    # Concordance summary across all cancers
    sig_both   = combined[(combined["q_value"] < Q_THRESH) & (combined["q_burden"] < Q_THRESH)]
    sig_atlas  = combined[(combined["q_value"] < Q_THRESH) & (combined["q_burden"] >= Q_THRESH)]
    sig_burden = combined[(combined["q_value"] >= Q_THRESH) & (combined["q_burden"] < Q_THRESH)]
    print(f"\nConcordance (all cancers pooled):")
    print(f"  Both significant  : {len(sig_both)}")
    print(f"  Atlas only         : {len(sig_atlas)}")
    print(f"  Burden only        : {len(sig_burden)}")

    print("Done.")


if __name__ == "__main__":
    main()
