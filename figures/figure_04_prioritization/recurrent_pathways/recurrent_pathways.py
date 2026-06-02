"""
Recurrent pathways across cancer types.

Produces two figures:
  1. recurrent_lollipop.png  — Horizontal lollipop of top pathways by number of
                               significant cancer types; dot colored by median Δμ.
  2. recurrent_dot_matrix.png — Dot matrix (pathways × cancers) showing which
                                cancers contributed, colored by Δμ.
"""
from pathlib import Path
import sys
import os
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.patches import FancyArrowPatch
import seaborn as sns

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import FILTERED_RESULTS_DISTANCES_P, FIGURES_P, CANCER_FULLNAME, set_paper_palette

set_paper_palette()

# ── Configuration ─────────────────────────────────────────────────────────────
Q_THRESH  = 0.05
TOP_N     = 30        # pathways shown in both figures
CMAP_NAME = "white_red"   # low Δμ → white, high Δμ → red

from definitions import COLOR_MAP as _COLOR_MAP
_WHITE_RED = mcolors.LinearSegmentedColormap.from_list(
    CMAP_NAME, ["#f5f5f5", _COLOR_MAP["pathogenic"]]
)
plt.colormaps.register(_WHITE_RED, name=CMAP_NAME, force=True)
OUT_DIR   = Path(FIGURES_P) / "figure_04_prioritization" / "recurrent_pathways"

CANCER_LABELS = {
    **CANCER_FULLNAME,
    # aliases that appear in the data but not in CANCER_FULLNAME
    "colorectal":  "Colorectal",
    "glioma":      "Glioma",
    "liver":       "Liver",
    "lung":        "Lung",
    "renal":       "Renal Cell Carcinoma",
    "uterine":     "Uterine",
    "pan_cancer":  "Pan-Cancer",
    "soft_tissue": "Soft Tissue Sarcoma",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean_name(raw: str) -> str:
    """Strip KEGG boilerplate from pathway names."""
    for suffix in [" - Homo sapiens (human)", " - Homo sapiens"]:
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
    return raw.strip()


def _cancer_label(code: str) -> str:
    full = CANCER_LABELS.get(code, code.upper())
    # Abbreviate very long names
    if len(full) > 35:
        words = full.split()
        full = " ".join(words[:3]) + "…"
    return full


# ── Data loading ──────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(FILTERED_RESULTS_DISTANCES_P, "*.csv")))
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, on_bad_lines="skip")
        except Exception:
            continue
        if df.empty or "delta_means" not in df.columns or "q_value" not in df.columns:
            continue
        df["cancer"] = os.path.splitext(os.path.basename(f))[0]
        dfs.append(df)

    if not dfs:
        raise RuntimeError(f"No valid CSVs found in {FILTERED_RESULTS_DISTANCES_P}")

    all_df = pd.concat(dfs, ignore_index=True)
    all_df["delta_means"] = pd.to_numeric(all_df["delta_means"], errors="coerce")
    all_df["q_value"]     = pd.to_numeric(all_df["q_value"],     errors="coerce")

    # Clean pathway names
    if "pathway_name" in all_df.columns:
        all_df["pathway_name"] = all_df["pathway_name"].fillna(all_df["pathway"]).apply(_clean_name)
    else:
        all_df["pathway_name"] = all_df["pathway"]

    return all_df.dropna(subset=["delta_means", "q_value"])


def build_summary(all_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns:
        summary  — one row per pathway, sorted descending by n_sig_cancers
        sig_df   — only significant rows (for the dot matrix)
    """
    sig_df = all_df[all_df["q_value"] < Q_THRESH].copy()

    # Per-pathway stats across ALL cancers
    grp = all_df.groupby("pathway")
    summary = pd.DataFrame({
        "pathway_name":   grp["pathway_name"].first(),
        "n_sig_cancers":  sig_df.groupby("pathway")["cancer"].nunique(),
        "median_delta":   sig_df.groupby("pathway")["delta_means"].median(),
        "mean_delta":     sig_df.groupby("pathway")["delta_means"].mean(),
    }).fillna(0)

    summary = summary[summary["n_sig_cancers"] > 0]
    summary = summary.sort_values("n_sig_cancers", ascending=False).head(TOP_N)

    return summary, sig_df


# ── Figure 1: Lollipop ────────────────────────────────────────────────────────

def plot_lollipop(summary: pd.DataFrame, n_cancers_total: int) -> None:
    df = summary.iloc[::-1].copy()   # reverse so highest count is at top

    cmap  = plt.colormaps[CMAP_NAME]
    vmin  = summary["median_delta"].min()
    vmax  = summary["median_delta"].max()
    norm  = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax) if vmin < 0 < vmax \
            else mcolors.Normalize(vmin=vmin, vmax=vmax)
    colors = [cmap(norm(v)) for v in df["median_delta"]]

    fig_h = max(8, TOP_N * 0.38)
    fig, ax = plt.subplots(figsize=(11, fig_h))

    y = np.arange(len(df))

    # Stems
    for yi, count in zip(y, df["n_sig_cancers"]):
        ax.plot([0, count], [yi, yi], color="#cccccc", linewidth=1.6, zorder=1)

    # Dots
    sc = ax.scatter(
        df["n_sig_cancers"], y,
        c=df["median_delta"].values,
        cmap=CMAP_NAME,
        norm=norm,
        s=180,
        zorder=3,
        linewidths=0.6,
        edgecolors="#555555",
    )

    # Colorbar
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.025, aspect=30)
    cbar.set_label("Median Δμ (significant cancers)", fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    # Axis styling
    ax.set_yticks(y)
    ax.set_yticklabels(df["pathway_name"], fontsize=9.5)
    ax.set_xlabel("Number of significant cancer types  (q < 0.05)", fontsize=12, labelpad=8)
    ax.set_xlim(-0.5, n_cancers_total + 0.5)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.tick_params(axis="x", labelsize=10)

    # Reference line at n_cancers_total
    ax.axvline(n_cancers_total, color="#bbbbbb", linewidth=1, linestyle=":", zorder=0)

    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", linestyle=":", alpha=0.4, zorder=0)

    fig.suptitle(
        f"Recurrent Pathways Across Cancer Types  (top {TOP_N})",
        fontsize=15, fontweight="bold", y=1.01,
    )
    fig.tight_layout()

    out = OUT_DIR / "recurrent_lollipop.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Figure 2: Dot matrix ─────────────────────────────────────────────────────

def plot_dot_matrix(summary: pd.DataFrame, sig_df: pd.DataFrame, all_df: pd.DataFrame) -> None:
    pathways = list(summary.index)           # top-N, highest count first
    path_names = summary["pathway_name"].tolist()

    # Cancer order: sort by number of significant pathways (most on top)
    cancer_counts = sig_df[sig_df["pathway"].isin(pathways)].groupby("cancer")["pathway"].nunique()
    cancers = cancer_counts.sort_values(ascending=False).index.tolist()

    cmap = plt.colormaps[CMAP_NAME]
    vmin = all_df.loc[all_df["pathway"].isin(pathways), "delta_means"].quantile(0.05)
    vmax = all_df.loc[all_df["pathway"].isin(pathways), "delta_means"].quantile(0.95)
    norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax) if vmin < 0 < vmax \
           else mcolors.Normalize(vmin=vmin, vmax=vmax)

    # Build lookup: (cancer, pathway) → delta_means / significance
    pivot_delta = (
        all_df[all_df["pathway"].isin(pathways)]
        .pivot_table(index="cancer", columns="pathway", values="delta_means", aggfunc="first")
        .reindex(index=cancers, columns=pathways)
    )
    _sig_pivot = (
        all_df[all_df["pathway"].isin(pathways)]
        .assign(is_sig=lambda d: d["q_value"] < Q_THRESH)
        .pivot_table(index="cancer", columns="pathway", values="is_sig", aggfunc="first")
        .reindex(index=cancers, columns=pathways)
    )
    pivot_sig = _sig_pivot.where(_sig_pivot.notna(), other=False).astype(bool)

    n_cancers = len(cancers)
    n_paths   = len(pathways)

    fig_w = max(14, n_paths * 0.55)
    fig_h = max(6,  n_cancers * 0.52)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    DOT_SIG   = 220   # significant dot size
    DOT_INSIG =  35   # present but not significant (small grey)

    for ci, cancer in enumerate(cancers):
        for pi, pathway in enumerate(pathways):
            delta = pivot_delta.loc[cancer, pathway] if cancer in pivot_delta.index else np.nan
            is_sig = pivot_sig.loc[cancer, pathway] if cancer in pivot_sig.index else False

            if pd.isna(delta):
                continue  # pathway not tested for this cancer → no dot

            if is_sig:
                color = cmap(norm(delta))
                ax.scatter(pi, ci, s=DOT_SIG, color=color,
                           edgecolors="#555555", linewidths=0.5, zorder=3)
            else:
                ax.scatter(pi, ci, s=DOT_INSIG, color="#dddddd",
                           edgecolors="#aaaaaa", linewidths=0.3, zorder=2)

    # Grid lines
    for pi in range(n_paths):
        ax.axvline(pi, color="#e8e8e8", linewidth=0.6, zorder=0)
    for ci in range(n_cancers):
        ax.axhline(ci, color="#e8e8e8", linewidth=0.6, zorder=0)

    # Colorbar
    sm = cm.ScalarMappable(cmap=CMAP_NAME, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.01, fraction=0.015, aspect=25)
    cbar.set_label("Δμ", fontsize=11)
    cbar.ax.tick_params(labelsize=9)

    # Axis labels
    ax.set_xticks(range(n_paths))
    ax.set_xticklabels(path_names, rotation=55, ha="right", fontsize=8)
    ax.set_yticks(range(n_cancers))
    ax.set_yticklabels([_cancer_label(c) for c in cancers], fontsize=9)
    ax.set_xlim(-0.6, n_paths - 0.4)
    ax.set_ylim(-0.6, n_cancers - 0.4)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)

    # Legend for dot sizes
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#888888",
               markeredgecolor="#555555", markersize=np.sqrt(DOT_SIG) * 0.55,
               label=f"Significant (q < {Q_THRESH})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#dddddd",
               markeredgecolor="#aaaaaa", markersize=np.sqrt(DOT_INSIG) * 0.55,
               label="Tested, not significant"),
    ]
    ax.legend(handles=legend_elements, loc="upper right",
              bbox_to_anchor=(1.0, 1.14), fontsize=9, frameon=True, framealpha=0.9)

    fig.suptitle(
        f"Pathway–Cancer Significance Map  (top {TOP_N} recurrent pathways)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()

    out = OUT_DIR / "recurrent_dot_matrix.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data…")
    all_df = load_data()
    n_cancers_total = all_df["cancer"].nunique()
    print(f"  {len(all_df):,} rows across {n_cancers_total} cancer types")

    print("Building summary…")
    summary, sig_df = build_summary(all_df)
    print(f"  {len(summary)} pathways significant in ≥1 cancer type (showing top {TOP_N})")

    print("Plotting lollipop…")
    plot_lollipop(summary, n_cancers_total)

    print("Plotting dot matrix…")
    plot_dot_matrix(summary, sig_df, all_df)

    print("Done.")


if __name__ == "__main__":
    main()
