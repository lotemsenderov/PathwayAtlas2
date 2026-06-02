"""
Cancer specificity plot.

For each pathway:
  X = number of significant cancer types  (breadth)
  Y = max Δμ  OR  max −log₁₀(q)          (strength)

Two separate PNGs:
  specificity_delta.png   — Y = max Δμ across significant cancers
  specificity_neglogq.png — Y = max −log₁₀(q) across all cancers

Regions:
  top-left  → cancer-specific hits  (few cancers, strong signal)
  top-right → recurrent hits        (many cancers, strong signal)
"""
from pathlib import Path
import sys
import os
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import seaborn as sns
from adjustText import adjust_text

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import FILTERED_RESULTS_DISTANCES_P, FIGURES_P, COLOR_MAP, set_paper_palette

set_paper_palette()

OUT_DIR  = Path(FIGURES_P) / "figure_04_prioritization" / "cancer_specificity"
Q_THRESH = 0.05

# How many pathway labels to annotate in each figure
N_LABEL_SPECIFIC  = 12   # top by Y among low-x pathways
N_LABEL_RECURRENT = 12   # top by Y among high-x pathways

FS_LABEL = 13
FS_TICK  = 11
FS_ANNOT =  8

PATHOGENIC_COLOR = COLOR_MAP["pathogenic"]

# ── Data loading ──────────────────────────────────────────────────────────────

def _clean_name(raw: str) -> str:
    for suffix in [" - Homo sapiens (human)", " - Homo sapiens"]:
        if isinstance(raw, str) and raw.endswith(suffix):
            raw = raw[: -len(suffix)]
    return raw.strip() if isinstance(raw, str) else str(raw)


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
        raise RuntimeError(f"No valid CSVs in {FILTERED_RESULTS_DISTANCES_P}")

    all_df = pd.concat(dfs, ignore_index=True)
    all_df["delta_means"] = pd.to_numeric(all_df["delta_means"], errors="coerce")
    all_df["q_value"]     = pd.to_numeric(all_df["q_value"],     errors="coerce")
    if "pathway_name" in all_df.columns:
        all_df["pathway_name"] = all_df["pathway_name"].apply(_clean_name)
    else:
        all_df["pathway_name"] = all_df["pathway"]
    return all_df.dropna(subset=["delta_means", "q_value"])


def build_summary(all_df: pd.DataFrame) -> pd.DataFrame:
    sig = all_df[all_df["q_value"] < Q_THRESH]
    eps = all_df["q_value"].replace(0, np.nan).min(skipna=True) / 10

    grp_all = all_df.groupby("pathway")
    grp_sig = sig.groupby("pathway")

    summary = pd.DataFrame({
        "pathway_name":  grp_all["pathway_name"].first(),
        "n_sig_cancers": grp_sig["cancer"].nunique(),
        "max_delta":     grp_sig["delta_means"].max(),
        "max_neg_logq":  grp_all.apply(
            lambda g: (-np.log10(g["q_value"].clip(lower=eps))).max(),
            include_groups=False,
        ),
    }).fillna({"n_sig_cancers": 0, "max_delta": np.nan})

    return summary[summary["n_sig_cancers"] > 0].copy()


# ── Shared plot helper ────────────────────────────────────────────────────────

def _make_fig(
    summary: pd.DataFrame,
    y_col: str,
    y_label: str,
    out_name: str,
    n_cancers_total: int,
) -> None:
    df = summary.dropna(subset=[y_col]).copy()

    x = df["n_sig_cancers"].values
    y = df[y_col].values

    # Colour by n_sig_cancers: white → pathogenic color
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "_spec", ["#f5f5f5", PATHOGENIC_COLOR]
    )
    norm = mcolors.Normalize(vmin=1, vmax=x.max())
    colors = cmap(norm(x))

    fig, ax = plt.subplots(figsize=(10, 7))

    sc = ax.scatter(
        x, y,
        c=x,
        cmap=cmap,
        norm=norm,
        s=70,
        linewidths=0.5,
        edgecolors="#555555",
        zorder=3,
        alpha=0.85,
    )

    # Colorbar
    cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.025, aspect=28)
    cbar.set_label("Number of significant cancers", fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    cbar.locator = plt.MaxNLocator(integer=True)
    cbar.update_ticks()

    # ── Region shading ────────────────────────────────────────────────────────
    x_mid = np.median(x)
    y_mid = np.percentile(y, 60)

    ax.axvline(x_mid, color="#cccccc", linewidth=1, linestyle="--", zorder=1)
    ax.axhline(y_mid, color="#cccccc", linewidth=1, linestyle="--", zorder=1)

    ax_kw = dict(transform=ax.transAxes, fontsize=10, alpha=0.55, fontstyle="italic")
    ax.text(0.02, 0.97, "Cancer-specific hits", va="top", ha="left",
            color="#444444", **ax_kw)
    ax.text(0.98, 0.97, "Recurrent hits", va="top", ha="right",
            color=PATHOGENIC_COLOR, **ax_kw)

    # ── Label selection ───────────────────────────────────────────────────────
    # Specific: low x, high y
    specific_mask = x <= x_mid
    recurrent_mask = x > x_mid

    def top_idx(mask, n):
        sub = np.where(mask)[0]
        return sub[np.argsort(y[sub])[::-1][:n]]

    label_idx = np.union1d(
        top_idx(specific_mask,  N_LABEL_SPECIFIC),
        top_idx(recurrent_mask, N_LABEL_RECURRENT),
    )

    texts = []
    for i in label_idx:
        name = df["pathway_name"].iloc[i]
        # Wrap long names
        if len(name) > 40:
            mid = name.rfind(" ", 0, 40)
            name = name[:mid] + "\n" + name[mid + 1:] if mid > 0 else name[:40] + "…"
        texts.append(
            ax.text(
                x[i], y[i], name,
                fontsize=FS_ANNOT,
                color="#222222",
                ha="center",
                va="bottom",
                zorder=5,
            )
        )

    adjust_text(
        texts,
        x=x[label_idx],
        y=y[label_idx],
        ax=ax,
        arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7),
        expand=(1.2, 1.4),
        force_text=(0.4, 0.6),
    )

    # ── Axes ──────────────────────────────────────────────────────────────────
    ax.set_xlabel("Number of significant cancer types  (q < 0.05)", fontsize=FS_LABEL, labelpad=8)
    ax.set_ylabel(y_label, fontsize=FS_LABEL, labelpad=8)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.tick_params(labelsize=FS_TICK)
    ax.set_xlim(0.3, n_cancers_total + 0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(linestyle=":", alpha=0.35, zorder=0)

    fig.tight_layout()
    out = OUT_DIR / out_name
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
    summary = build_summary(all_df)
    print(f"  {len(summary)} pathways with ≥1 significant cancer type")

    print("Plotting specificity_delta.png…")
    _make_fig(
        summary,
        y_col="max_delta",
        y_label=r"Max $\Delta\mu$  (across significant cancers)",
        out_name="specificity_delta.png",
        n_cancers_total=n_cancers_total,
    )

    print("Plotting specificity_neglogq.png…")
    _make_fig(
        summary,
        y_col="max_neg_logq",
        y_label=r"Max $-\log_{10}(q)$  (across all cancers)",
        out_name="specificity_neglogq.png",
        n_cancers_total=n_cancers_total,
    )

    print("Done.")


if __name__ == "__main__":
    main()
