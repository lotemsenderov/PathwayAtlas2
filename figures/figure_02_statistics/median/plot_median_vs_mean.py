from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import FIGURES_P, COLOR_MAP, set_paper_palette


set_paper_palette()
sns.set_palette("Set2")
sns.set_theme(style="whitegrid", context="talk", font_scale=0.95)
plt.rcParams.update({
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "grid.linestyle": ":",
    "grid.alpha": 0.35,
})


def plot_summary(summary_csv: str, save_prefix: str | None = None):
    summary_path = Path(summary_csv)
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary CSV not found: {summary_path}")

    df = pd.read_csv(summary_path)
    required = {"delta_means", "delta_median", "difference"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Summary CSV is missing columns: {sorted(missing)}")

    if save_prefix is None:
        save_prefix = summary_path.stem.replace("_summary", "")

    out_dir = Path(FIGURES_P) / "figure_02_statistics" / "median"
    out_dir.mkdir(parents=True, exist_ok=True)

    corr = df[["delta_means", "delta_median"]].corr(method="spearman").iloc[0, 1]
    mae = float(np.mean(np.abs(df["difference"])))
    print(f"[INFO] Loaded {len(df)} rows from {summary_path}")
    print(f"[INFO] Spearman correlation: {corr:.4f}")
    print(f"[INFO] Mean abs. difference: {mae:.4f}")

    # use teal from COLOR_MAP for both panels
    scatter_color = COLOR_MAP.get('teal', '#2a6f97')
    hist_color = COLOR_MAP.get('teal', '#2a6f97')

    scatter_fig, scatter_ax = plt.subplots(figsize=(7.2, 6.5), constrained_layout=True)
    sns.scatterplot(
        data=df,
        x="delta_means",
        y="delta_median",
        s=20,
        alpha=0.45,
        edgecolor=None,
        color=scatter_color,
        ax=scatter_ax,
    )
    lims = [min(df["delta_means"].min(), df["delta_median"].min()),
            max(df["delta_means"].max(), df["delta_median"].max())]
    scatter_ax.plot(lims, lims, color="#444444", ls="--", lw=1.5, zorder=1)
    scatter_ax.set_xlabel("Delta means")
    scatter_ax.set_ylabel("Delta median")
    scatter_ax.set_aspect("equal", adjustable="box")

    legend_handles = [
        Line2D([], [], color="none", label=f"Spearman r = {corr:.3f}"),
        Line2D([], [], color="none", label=f"n = {len(df):,}"),
        Line2D([], [], color="none", label=f"MAE = {mae:.4f}"),
    ]
    scatter_ax.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        fancybox=True,
        framealpha=0.92,
        edgecolor="#999999",
        prop={"size": 13},
        handlelength=0,
        handletextpad=0,
        borderpad=0.55,
        labelspacing=0.35,
    )

    scatter_fig_path = out_dir / f"{save_prefix}_scatter.png"
    sns.despine(fig=scatter_fig)
    scatter_fig.savefig(scatter_fig_path, dpi=600, bbox_inches="tight")
    plt.close(scatter_fig)

    hist_fig, hist_ax = plt.subplots(figsize=(7.2, 6.5), constrained_layout=True)
    hist_fig.suptitle("Delta Means vs Delta Median", fontsize=18, fontweight="bold")
    sns.histplot(
        df["difference"],
        bins=40,
        kde=True,
        color=hist_color,
        edgecolor="white",
        linewidth=0.4,
        ax=hist_ax,
    )
    hist_ax.axvline(0, color="#444444", ls="--", lw=1.5)
    hist_ax.set_title("Delta median - delta means", pad=12)
    hist_ax.set_xlabel("Difference")
    hist_ax.set_ylabel("Count")

    hist_fig_path = out_dir / f"{save_prefix}_histogram.png"
    sns.despine(fig=hist_fig)
    hist_fig.savefig(hist_fig_path, dpi=600, bbox_inches="tight")
    plt.close(hist_fig)

    print(f"[INFO] Saved figure to {scatter_fig_path}")
    print(f"[INFO] Saved figure to {hist_fig_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot delta means vs delta median from a prepared summary CSV.")
    parser.add_argument("summary_csv", help="Path to the CSV produced by median_vs_mean.py")
    parser.add_argument("--prefix", default=None, help="Optional output prefix; defaults to the CSV stem.")
    args = parser.parse_args()

    plot_summary(args.summary_csv, save_prefix=args.prefix)


if __name__ == "__main__":
    main()