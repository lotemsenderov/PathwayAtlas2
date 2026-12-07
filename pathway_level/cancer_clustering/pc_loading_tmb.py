"""
PC loadings analysis and TMB correlation for cancer-type PCA.

Extends cancer_clustering.py:
  1. Extracts and plots PC1 / PC2 loadings — which KEGG pathways drive each axis.
  2. Annotates top contributors as burden-associated vs lineage-specific.
  3. Correlates PC1 cancer scores with raw TMB (median mutations per patient
     from cBioPortal data) to test whether PC1 is a biological or technical axis.

Outputs (written to the same folder as cancer_clustering.py outputs):
  pc_loadings_pc1.png          top/bottom PC1 loadings barplot
  pc_loadings_pc2.png          top/bottom PC2 loadings barplot
  pc_loadings_data.csv         full loading table (pathway, pc1, pc2, category)
  pc1_vs_tmb.png               scatter PC1 score vs log10(median TMB per patient)
  pc1_tmb_correlation.txt      Pearson / Spearman r and p-values
"""

from pathlib import Path
import sys
import os
import glob

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from definitions import (
    FILTERED_RESULTS_DISTANCES_P,
    CBIO_CANCER_MUTATIONS_P,
    CANCER_SUBTYPES,
    FIGURES_P,
    COLOR_MAP,
    set_paper_palette,
)

set_paper_palette()

OUT_DIR = Path(FIGURES_P) / "figure_03_validation" / "cancer_clustering"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_N_LOADINGS = 20   # top + bottom pathways shown per PC
MIN_PATHWAYS   = 50   # min non-NaN pathways per cancer to include in PCA

# ── Pathway category annotations ───────────────────────────────────────────────
# Burden / hypermutation-associated: tend to accumulate passengers in high-TMB tumors
BURDEN_PATHWAYS = {
    "hsa04740",  # Olfactory transduction (archetypal passenger)
    "hsa04080",  # Neuroactive ligand-receptor interaction
    "hsa04060",  # Cytokine-cytokine receptor interaction
    "hsa05200",  # Pathways in cancer
    "hsa04010",  # MAPK signaling
    "hsa04151",  # PI3K-Akt signaling
    "hsa04015",  # Rap1 signaling
    "hsa04144",  # Endocytosis
    "hsa04114",  # Oocyte meiosis
}

# Lineage / tissue-specificity: expected to vary across cancer types by origin
LINEAGE_PATHWAYS = {
    "hsa04310",  # Wnt signaling
    "hsa04350",  # TGF-beta signaling
    "hsa04512",  # Focal adhesion
    "hsa04514",  # Cell adhesion molecules
    "hsa04520",  # Adherens junction
    "hsa04530",  # Tight junction
    "hsa04670",  # Leukocyte transendothelial migration
    "hsa04630",  # JAK-STAT signaling
    "hsa04340",  # Hedgehog signaling
    "hsa04330",  # Notch signaling
    "hsa04390",  # Hippo signaling
    "hsa04072",  # Phospholipase D signaling
    "hsa04726",  # Serotonergic synapse
    "hsa04728",  # Dopaminergic synapse
    "hsa04022",  # cGMP-PKG signaling
}


# ── Data loading (mirrors cancer_clustering.py) ────────────────────────────────

def _clean_name(name: str) -> str:
    for suffix in [" - Homo sapiens (human)", " - Homo sapiens"]:
        name = name.replace(suffix, "")
    return name.strip()


def load_delta_matrix() -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Returns (matrix, id_to_name):
      matrix    — (n_cancers × n_pathways) DataFrame of delta_means, NaN for missing.
      id_to_name — {pathway_id: short human-readable name}.
    Mirrors the loading logic in cancer_clustering.py (hsa-prefixed pathways only,
    cancers with < MIN_PATHWAYS non-NaN values excluded).
    """
    files = sorted(glob.glob(os.path.join(FILTERED_RESULTS_DISTANCES_P, "*.csv")))
    if not files:
        raise FileNotFoundError(f"No CSV files in {FILTERED_RESULTS_DISTANCES_P}")

    # Skip category-level aggregate files (keys of CANCER_SUBTYPES, e.g. "colorectal", "lung")
    skip = {k.lower() for k in CANCER_SUBTYPES.keys()}

    records:    dict[str, pd.Series] = {}
    id_to_name: dict[str, str]       = {}

    for fpath in files:
        cancer = Path(fpath).stem
        if cancer.lower() in skip:
            continue
        df = pd.read_csv(fpath, on_bad_lines="skip")
        df.columns = df.columns.str.strip()
        if "delta_means" not in df.columns:
            continue
        id_col = df.columns[0]
        mask = df[id_col].astype(str).str.lower().str.startswith("hsa")
        df = (df[mask]
              .dropna(subset=[id_col, "delta_means"])
              .drop_duplicates(subset=[id_col])
              .copy())
        if "pathway_name" in df.columns:
            for _, row in df[[id_col, "pathway_name"]].iterrows():
                id_to_name[row[id_col]] = _clean_name(str(row["pathway_name"]))
        records[cancer] = df.set_index(id_col)["delta_means"]

    matrix = pd.DataFrame(records).T
    matrix = matrix[matrix.count(axis=1) >= MIN_PATHWAYS]
    print(f"  Matrix: {matrix.shape[0]} cancers × {matrix.shape[1]} pathways")
    return matrix, id_to_name


# ── TMB from cBioPortal mutation files ─────────────────────────────────────────

def compute_tmb(cancer_names: list[str]) -> pd.Series:
    """
    Median mutations per patient per cancer type, from cBioPortal missense
    mutation files (PatientId column).  Returns a Series indexed by cancer name.
    Falls back to mean mutation count if median is unavailable.
    """
    tmb: dict[str, float] = {}
    for cancer in cancer_names:
        fpath = os.path.join(CBIO_CANCER_MUTATIONS_P, f"{cancer}.csv")
        if not os.path.exists(fpath):
            continue
        try:
            df = pd.read_csv(fpath, usecols=["PatientId"], low_memory=False)
            per_patient = df["PatientId"].value_counts()
            tmb[cancer] = float(per_patient.median())
        except Exception as exc:
            print(f"  [WARN] TMB for {cancer}: {exc}")
    return pd.Series(tmb, name="tmb")


# ── PCA (identical setup to cancer_clustering.py) ──────────────────────────────

def run_pca(matrix: pd.DataFrame, n_components: int = 10):
    X        = matrix.fillna(0).values
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    n_comp   = min(n_components, X_scaled.shape[0] - 1, X_scaled.shape[1])
    pca      = PCA(n_components=n_comp)
    coords   = pca.fit_transform(X_scaled)
    return coords, pca


# ── Plots ──────────────────────────────────────────────────────────────────────

def _pathway_color(pid: str) -> str:
    if pid in BURDEN_PATHWAYS:
        return COLOR_MAP.get("pathogenic", "#d62728")
    if pid in LINEAGE_PATHWAYS:
        return COLOR_MAP.get("teal", "#2ca02c")
    return COLOR_MAP.get("grey", "#aaaaaa")


def plot_loadings(loadings: np.ndarray, pathway_ids: list[str],
                  id_to_name: dict[str, str], pc_idx: int,
                  var_exp: float) -> None:
    """Horizontal barplot of top N positive and bottom N negative loadings."""
    ranked     = np.argsort(loadings)
    top_idx    = ranked[-TOP_N_LOADINGS:][::-1]   # most positive
    bottom_idx = ranked[:TOP_N_LOADINGS]           # most negative
    sel_idx    = list(top_idx) + list(bottom_idx)

    labels, values, colors = [], [], []
    for i in sel_idx:
        pid  = pathway_ids[i]
        name = id_to_name.get(pid, pid)
        if len(name) > 50:
            name = name[:47] + "..."
        labels.append(f"{name}  [{pid}]")
        values.append(loadings[i])
        colors.append(_pathway_color(pid))

    y = np.arange(len(sel_idx))

    fig, ax = plt.subplots(figsize=(11, max(7, len(sel_idx) * 0.33)))
    ax.barh(y, values, color=colors, edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.axvline(0, color="black", linewidth=0.8)
    # Separator between top-positive and top-negative blocks
    ax.axhline(TOP_N_LOADINGS - 0.5, color="#cccccc", linewidth=1, linestyle="--")
    ax.set_xlabel(f"PC{pc_idx + 1} loading", fontsize=12)
    ax.set_title(
        f"PC{pc_idx + 1}  ({var_exp:.1f}% variance explained) — "
        f"top {TOP_N_LOADINGS} positive and negative pathway loadings",
        fontsize=11, pad=10,
    )
    ax.spines[["top", "right"]].set_visible(False)

    legend_patches = [
        mpatches.Patch(color=COLOR_MAP.get("pathogenic", "#d62728"), label="Burden-associated"),
        mpatches.Patch(color=COLOR_MAP.get("teal",       "#2ca02c"), label="Lineage-specific"),
        mpatches.Patch(color=COLOR_MAP.get("grey",       "#aaaaaa"), label="Other"),
    ]
    ax.legend(handles=legend_patches, fontsize=9, loc="lower right", framealpha=0.85)

    fig.tight_layout()
    out_png = OUT_DIR / f"pc_loadings_pc{pc_idx + 1}.png"
    out_pdf = OUT_DIR / f"pc_loadings_pc{pc_idx + 1}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out_png}, {out_pdf}")


def plot_pc1_vs_tmb(pc1_scores: pd.Series, tmb: pd.Series,
                    var_exp: float) -> None:
    """Scatter PC1 score vs log10(median mutations per patient), Pearson+Spearman."""
    merged = pd.concat([pc1_scores.rename("pc1"), tmb], axis=1).dropna()
    if len(merged) < 3:
        print(f"  [WARN] Only {len(merged)} cancer(s) with both PC1 and TMB — skipping plot")
        return

    x = merged["pc1"].values
    y = np.log10(merged["tmb"].values + 1)

    pr, pp = stats.pearsonr(x, y)
    sr, sp = stats.spearmanr(x, y)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.scatter(x, y, s=90, edgecolors="black", linewidths=0.6,
               color=COLOR_MAP.get("teal", "#17a589"), zorder=3)

    for cancer, row in merged.iterrows():
        ax.annotate(cancer,
                    xy=(row["pc1"], np.log10(row["tmb"] + 1)),
                    fontsize=8, xytext=(4, 3), textcoords="offset points",
                    color="#333333")

    m, b = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 200)
    ax.plot(x_line, m * x_line + b, color="#888888",
            linewidth=1.4, linestyle="--", alpha=0.75, zorder=2)

    ax.text(
        0.97, 0.05,
        f"Pearson  r = {pr:+.3f},  p = {pp:.3g}\n"
        f"Spearman ρ = {sr:+.3f},  p = {sp:.3g}\n"
        f"n = {len(merged)} cancer types",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cccccc", alpha=0.9),
    )

    ax.set_xlabel(f"PC1 score  ({var_exp:.1f}% variance explained)", fontsize=12)
    ax.set_ylabel("log₁₀(median mutations per patient + 1)", fontsize=12)
    ax.set_title(
        "PC1 score vs. Tumor Mutational Burden\n"
        "(positive correlation → PC1 is a residual TMB axis; "
        "weak/null → biological)",
        fontsize=10, pad=10,
    )
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    out_png = OUT_DIR / "pc1_vs_tmb.png"
    out_pdf = OUT_DIR / "pc1_vs_tmb.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out_png}, {out_pdf}")

    # Write stats file
    lines = [
        "PC1 score vs. log10(median mutations per patient + 1)",
        "=" * 56,
        f"n cancer types : {len(merged)}",
        f"Pearson  r     : {pr:+.4f}   p = {pp:.4g}",
        f"Spearman ρ     : {sr:+.4f}   p = {sp:.4g}",
        "",
        "Interpretation:",
        "  |r| > 0.5, p < 0.05 → PC1 substantially tracks TMB (technical axis).",
        "  |r| < 0.3 or p > 0.05 → PC1 is largely TMB-independent (biological axis).",
        "",
        "Per-cancer data:",
        merged.assign(log10_tmb=y).to_string(),
    ]
    txt_out = OUT_DIR / "pc1_tmb_correlation.txt"
    txt_out.write_text("\n".join(lines) + "\n")
    print(f"  → {txt_out}")


# ── Console summary helpers ────────────────────────────────────────────────────

def _category_tag(pid: str) -> str:
    if pid in BURDEN_PATHWAYS:
        return "  [BURDEN]"
    if pid in LINEAGE_PATHWAYS:
        return "  [LINEAGE]"
    return ""


def print_top_loadings(loadings_df: pd.DataFrame, pc_col: str, label: str,
                       n: int = 10) -> None:
    sorted_df = loadings_df.sort_values(pc_col, ascending=False)
    print(f"\n── {label} top {n} positive ──")
    for _, row in sorted_df.head(n).iterrows():
        print(f"  {row[pc_col]:+.4f}  {row['pathway_name'][:60]}{_category_tag(row['pathway_id'])}")
    print(f"── {label} top {n} negative ──")
    for _, row in sorted_df.tail(n).iloc[::-1].iterrows():
        print(f"  {row[pc_col]:+.4f}  {row['pathway_name'][:60]}{_category_tag(row['pathway_id'])}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading delta_means matrix…")
    matrix, id_to_name = load_delta_matrix()

    pathway_ids = list(matrix.columns)

    print("Running PCA…")
    coords, pca = run_pca(matrix)
    var_exp = pca.explained_variance_ratio_ * 100
    print(f"  PC1: {var_exp[0]:.1f}%   PC2: {var_exp[1]:.1f}%")

    # ── Save full loadings table ───────────────────────────────────────────────
    loadings_df = pd.DataFrame({
        "pathway_id":   pathway_ids,
        "pathway_name": [id_to_name.get(p, p) for p in pathway_ids],
        "pc1_loading":  pca.components_[0],
        "pc2_loading":  pca.components_[1],
        "category":     [
            "burden"  if p in BURDEN_PATHWAYS  else
            "lineage" if p in LINEAGE_PATHWAYS else "other"
            for p in pathway_ids
        ],
    })
    loadings_csv = OUT_DIR / "pc_loadings_data.csv"
    loadings_df.sort_values("pc1_loading", ascending=False).to_csv(loadings_csv, index=False)
    print(f"  → {loadings_csv}")

    # ── Loading plots ─────────────────────────────────────────────────────────
    print("Plotting PC1 loadings…")
    plot_loadings(pca.components_[0], pathway_ids, id_to_name,
                  pc_idx=0, var_exp=var_exp[0])

    print("Plotting PC2 loadings…")
    plot_loadings(pca.components_[1], pathway_ids, id_to_name,
                  pc_idx=1, var_exp=var_exp[1])

    # ── PC1 vs TMB ────────────────────────────────────────────────────────────
    print("Computing TMB per cancer…")
    tmb = compute_tmb(list(matrix.index))
    print(f"  TMB available for {len(tmb)} / {len(matrix)} cancers")

    pc1_scores = pd.Series(coords[:, 0], index=matrix.index, name="pc1")
    print("Plotting PC1 vs TMB…")
    plot_pc1_vs_tmb(pc1_scores, tmb, var_exp=var_exp[0])

    # ── Console summary ───────────────────────────────────────────────────────
    print_top_loadings(loadings_df, "pc1_loading", "PC1")
    print_top_loadings(loadings_df, "pc2_loading", "PC2")

    # Fraction of top-N that fall into each category (quick sanity check)
    for pc_col, label in [("pc1_loading", "PC1"), ("pc2_loading", "PC2")]:
        top = loadings_df.nlargest(TOP_N_LOADINGS, pc_col)
        n_burden  = (top["category"] == "burden").sum()
        n_lineage = (top["category"] == "lineage").sum()
        print(f"\n{label} top-{TOP_N_LOADINGS} positive:  "
              f"{n_burden} burden-associated,  {n_lineage} lineage-specific")
        bot = loadings_df.nsmallest(TOP_N_LOADINGS, pc_col)
        n_burden  = (bot["category"] == "burden").sum()
        n_lineage = (bot["category"] == "lineage").sum()
        print(f"{label} top-{TOP_N_LOADINGS} negative:  "
              f"{n_burden} burden-associated,  {n_lineage} lineage-specific")

    print("\nDone.")


if __name__ == "__main__":
    main()
