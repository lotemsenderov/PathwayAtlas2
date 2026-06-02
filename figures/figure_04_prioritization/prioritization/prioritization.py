"""
2D Prioritization Panel: LLM novelty screen vs. biological confidence.

X-axis: novelty_score  (0=well-known, 1=no prior literature support)
Y-axis: confidence_score (0=weak, 1=strong mechanistic support)
Color:  delta_means (pathogenic shift)
Size:   -log10(q_value)

Top-right quadrant = novel + high-confidence → primary candidates.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from adjustText import adjust_text

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import RESULTS_P, FIGURES_P, COLOR_MAP, set_paper_palette

set_paper_palette()

# ── Config ─────────────────────────────────────────────────────────────────────
IN_CSV  = Path(RESULTS_P) / "gpt_biological_insights.csv"
OUT_DIR = Path(FIGURES_P) / "figure_04_prioritization" / "prioritization"

TOP_LABEL_N   = 12    # top candidates to label (by priority score)
MIN_QVAL      = 1e-6  # floor for -log10 sizing

CMAP_DELTA = mcolors.LinearSegmentedColormap.from_list(
    "white_red", ["#4a90d9", "#f5f5f5", COLOR_MAP["pathogenic"]]
)


def _shorten(name: str, n: int = 40) -> str:
    return name if len(name) <= n else name[:n - 1] + "…"


def load_data() -> pd.DataFrame:
    df = pd.read_csv(IN_CSV)
    required = {"novelty_score", "confidence_score", "delta_means", "q_value"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns: {missing}. "
            "Run p14_chatGPT_API_results_filtering.py first with the updated schema."
        )
    df = df.dropna(subset=list(required))
    df["neg_logq"] = -np.log10(df["q_value"].clip(lower=MIN_QVAL))
    # priority score: distance from top-right corner weighted by q
    df["priority"] = df["novelty_score"] * df["confidence_score"] * df["neg_logq"]
    return df


def plot_prioritization(df: pd.DataFrame) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))

    # ── Quadrant shading ──────────────────────────────────────────────────────
    ax.axvspan(0.5, 1.0, ymin=0.5, ymax=1.0, color="#fff3f0", zorder=0)  # top-right highlight

    # ── Quadrant dividers ─────────────────────────────────────────────────────
    ax.axvline(0.5, color="#cccccc", lw=0.8, ls="--", zorder=1)
    ax.axhline(0.5, color="#cccccc", lw=0.8, ls="--", zorder=1)

    # ── Scatter ───────────────────────────────────────────────────────────────
    vabs = np.abs(df["delta_means"]).quantile(0.97)
    norm = mcolors.TwoSlopeNorm(vcenter=0, vmin=-vabs, vmax=vabs)

    sizes = 30 + 120 * (df["neg_logq"] - df["neg_logq"].min()) / (
        df["neg_logq"].max() - df["neg_logq"].min() + 1e-9
    )

    sc = ax.scatter(
        df["novelty_score"],
        df["confidence_score"],
        c=df["delta_means"],
        s=sizes,
        cmap=CMAP_DELTA,
        norm=norm,
        alpha=0.75,
        linewidths=0.3,
        edgecolors="#888888",
        zorder=2,
    )

    # ── Colorbar ──────────────────────────────────────────────────────────────
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Δμ (delta means)", fontsize=10)
    cb.ax.tick_params(labelsize=8)

    # ── Size legend ───────────────────────────────────────────────────────────
    q_ticks = [0.05, 0.01, 0.001]
    size_handles = []
    for q in q_ticks:
        neglogq = -np.log10(q)
        s = 30 + 120 * (neglogq - df["neg_logq"].min()) / (
            df["neg_logq"].max() - df["neg_logq"].min() + 1e-9
        )
        h = ax.scatter([], [], s=s, color="#aaaaaa", edgecolors="#666666",
                       linewidths=0.5, label=f"q = {q}")
        size_handles.append(h)
    ax.legend(handles=size_handles, title="q-value", fontsize=8,
              title_fontsize=8, loc="lower left", framealpha=0.85)

    # ── Quadrant labels ───────────────────────────────────────────────────────
    kw = dict(fontsize=9, color="#888888", style="italic", zorder=3)
    ax.text(0.26, 0.97, "Known, high-confidence", ha="center", va="top",
            transform=ax.transAxes, **kw)
    ax.text(0.76, 0.97, "Novel candidates", ha="center", va="top",
            transform=ax.transAxes, color=COLOR_MAP["pathogenic"],
            fontsize=10, fontweight="bold", style="italic", zorder=3)
    ax.text(0.26, 0.50, "Known, uncertain", ha="center", va="top",
            transform=ax.transAxes, **kw)
    ax.text(0.76, 0.50, "Novel, uncertain", ha="center", va="top",
            transform=ax.transAxes, **kw)

    # ── Labels for top candidates ─────────────────────────────────────────────
    top = df.nlargest(TOP_LABEL_N, "priority")
    texts = []
    for _, row in top.iterrows():
        label = f"{_shorten(row['pathway_name'], 32)}\n({row['cancer_type'].upper()})"
        t = ax.text(row["novelty_score"], row["confidence_score"], label,
                    fontsize=6.5, zorder=4)
        texts.append(t)
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.5))

    # ── Axes ──────────────────────────────────────────────────────────────────
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Novelty score  (0 = known, 1 = no prior literature support)", fontsize=11)
    ax.set_ylabel("Biological confidence score  (0 = weak, 1 = strong)", fontsize=11)
    ax.set_title("LLM Novelty & Literature Screen\nPathway Prioritization",
                 fontsize=13, fontweight="bold")

    fig.tight_layout()
    out = OUT_DIR / "prioritization.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


def main() -> None:
    print("Loading GPT insights…")
    df = load_data()
    print(f"  {len(df)} pathway-cancer pairs loaded")
    plot_prioritization(df)
    print("Done.")


if __name__ == "__main__":
    main()
