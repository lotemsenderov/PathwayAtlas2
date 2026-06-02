"""
dNdScv Pathway Mutation-Burden Test vs PathwayAtlas
===================================================
Builds a pathway-level mutation-burden baseline from real dNdScv gene-level
output and compares it to PathwayAtlas, following dndscv_pathway_burden_tutorial.md.

The two methods ask different questions:
  - PathwayAtlas : are the missense mutations in this pathway unusually pathogenic?
  - Burden test  : are there more missense mutations in this pathway than a
                   neutral coding-mutation model expects?

Per-gene expected missense count (tutorial §3):
    expected_gene = n_mis / wmis_cv          (wmis_cv = covariate-corrected dN/dS)

Pathway-level test (tutorial §4-6):
    obs = Σ n_mis            over covered pathway genes
    exp = Σ (n_mis / wmis_cv) over covered pathway genes
    O/E = obs / exp
    p   = P(X ≥ obs | X ~ Poisson(exp))      [= poisson.sf(obs-1, exp)]
    q   = BH-corrected p across pathways within each cancer type

Coverage threshold:
    Same 40% rule as PathwayAtlas (definitions.PATHWAY_COVERAGE_THRESHOLD): a
    pathway is tested only if ≥40% of its genes map to a gene in the dNdScv
    reference (RefCDS hg19). The final comparison is an inner join with
    results/filtered_distances/, which is itself already 40%-coverage filtered.

Pipeline (run in order from the repo root):
    1. python figures/figure_03_validation/burden_test/preprocess_mc3.py
    2. Rscript figures/figure_03_validation/burden_test/run_dndscv.R
    3. python figures/figure_03_validation/burden_test/burden_test.py

Inputs
------
  results/dndscv/{cancer}.csv               – dNdScv sel_cv gene-level table
  data/kegg/filtered_pathway_id_to_metadata.pickle – pathway → KEGG gene list
  data/kegg_raw/genes/hsa_{id}.pickle       – KEGG gene → HGNC symbol(s)
  results/filtered_distances/{cancer}.csv   – PathwayAtlas results

Outputs
-------
  burden_results.csv          – full (cancer, pathway) table with obs/exp/O_E/p/q
  scatter_pan_cancer.png/.csv – pan-cancer scatter vs PathwayAtlas
  scatter_panel_top9.png/.csv – 3×3 panel for top 9 individual cancers
"""

from pathlib import Path
import sys
import glob
import pickle

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import poisson
from scipy.stats import false_discovery_control
from scipy.stats import gaussian_kde

from definitions import (
    FILTERED_RESULTS_DISTANCES_P, FILTERED_KEGG_PATHWAY_METADATA_FILE,
    KEGG_GENES_P, FIGURES_P, RESULTS_P,
    COLOR_MAP, set_paper_palette, PATHWAY_COVERAGE_THRESHOLD,
)

set_paper_palette()

OUT_DIR = Path(FIGURES_P) / "figure_03_validation" / "burden_test" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DNDSCV_RESULTS_P = Path(RESULTS_P) / "dndscv"

Q_THRESH  = 0.05
MIN_N_OBS = 3      # skip pathways with very few observed missense mutations
COVERAGE_FRAC = PATHWAY_COVERAGE_THRESHOLD / 100.0   # 0.40


# ── KEGG gene id → HGNC symbol (matched to dNdScv RefCDS) ─────────────────────

def load_refcds_symbols() -> set[str]:
    """Set of HGNC symbols present in the dNdScv reference (any sel_cv file)."""
    for f in sorted(glob.glob(str(DNDSCV_RESULTS_P / "*.csv"))):
        try:
            return set(pd.read_csv(f, usecols=["gene_name"])["gene_name"].astype(str))
        except Exception:
            continue
    return set()


def _kegg_gene_symbols(gene_id: str) -> list[str]:
    """All HGNC ref_names for a KEGG gene id (cleaned)."""
    fpath = Path(KEGG_GENES_P) / (gene_id.replace(":", "_") + ".pickle")
    if not fpath.exists():
        return []
    try:
        with open(fpath, "rb") as fh:
            g = pickle.load(fh)
    except Exception:
        return []
    return [str(n).rstrip(",").strip() for n in (g.get("ref_names") or []) if n]


def build_kegg_to_symbol(pathway_meta: dict, refcds: set[str]) -> dict[str, str]:
    """
    {kegg_gene_id: HGNC symbol that exists in the dNdScv RefCDS}.
    Picks the first ref_name (or alias) that matches RefCDS; otherwise omitted
    (gene counts as not covered).
    """
    all_genes: set[str] = set()
    for entry in pathway_meta.values():
        all_genes.update(entry.get("genes_ids", []))

    mapping: dict[str, str] = {}
    for gid in all_genes:
        for sym in _kegg_gene_symbols(gid):
            if sym in refcds:
                mapping[gid] = sym
                break
    print(f"  Mapped {len(mapping)}/{len(all_genes)} pathway genes to RefCDS symbols")
    return mapping


# ── Load dNdScv gene-level results ────────────────────────────────────────────

def load_dndscv(cancer: str) -> dict[str, tuple[int, float]] | None:
    """{HGNC symbol: (n_mis, wmis_cv)} for a cancer, or None if absent."""
    p = DNDSCV_RESULTS_P / f"{cancer}.csv"
    if not p.exists():
        return None
    try:
        df = pd.read_csv(p, usecols=["gene_name", "n_mis", "wmis_cv"])
    except Exception:
        return None
    out = {}
    for sym, n_mis, wmis in zip(df["gene_name"], df["n_mis"], df["wmis_cv"]):
        out[str(sym)] = (int(n_mis), float(wmis))
    return out


# ── Per-cancer pathway burden ─────────────────────────────────────────────────

def run_burden_one_cancer(
    cancer: str,
    pathway_meta: dict,
    kegg_to_symbol: dict[str, str],
) -> pd.DataFrame | None:
    dnds = load_dndscv(cancer)
    if not dnds:
        return None

    rows = []
    for pathway_id, entry in pathway_meta.items():
        genes = entry.get("genes_ids", [])
        n_total = len(genes)
        if n_total == 0:
            continue

        # Covered = pathway gene maps to a RefCDS symbol present in dNdScv output.
        # Use the set of unique symbols so genes sharing a symbol aren't double-counted.
        covered_symbols = {kegg_to_symbol[g] for g in genes
                           if g in kegg_to_symbol and kegg_to_symbol[g] in dnds}
        n_covered = len(covered_symbols)
        coverage_frac = n_covered / n_total
        if coverage_frac < COVERAGE_FRAC:
            continue

        # Tutorial sums: only genes with observed missense and positive dN/dS
        obs = 0
        exp = 0.0
        for sym in covered_symbols:
            n_mis, wmis = dnds[sym]
            if n_mis > 0 and wmis > 0:
                obs += n_mis
                exp += n_mis / wmis

        o_e = obs / exp if exp > 0 else np.nan
        if obs < MIN_N_OBS or exp <= 0:
            p = np.nan
        else:
            p = float(poisson.sf(int(obs) - 1, exp))

        rows.append({
            "pathway":         pathway_id,
            "n_pathway_genes": n_total,
            "n_covered_genes": n_covered,
            "coverage_frac":   round(coverage_frac, 4),
            "n_obs":           obs,
            "n_exp":           round(exp, 2) if exp > 0 else 0.0,
            "o_e_ratio":       round(o_e, 4) if not np.isnan(o_e) else np.nan,
            "p_burden":        p,
        })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    mask = df["p_burden"].notna()
    if mask.sum() > 0:
        df.loc[mask, "q_burden"] = false_discovery_control(df.loc[mask, "p_burden"])
    df["cancer"] = cancer
    return df


# ── Merge with PathwayAtlas (also enforces 40% coverage via filtered set) ─────

def merge_with_atlas(burden_df: pd.DataFrame, cancer: str) -> pd.DataFrame | None:
    p = Path(FILTERED_RESULTS_DISTANCES_P) / f"{cancer}.csv"
    if not p.exists():
        return None
    atlas = pd.read_csv(p, on_bad_lines="skip")
    atlas.columns = atlas.columns.str.strip()
    atlas["delta_means"] = pd.to_numeric(atlas["delta_means"], errors="coerce")
    atlas["q_value"]     = pd.to_numeric(atlas["q_value"],     errors="coerce")
    atlas = atlas.dropna(subset=["delta_means", "q_value"])
    merged = burden_df.merge(
        atlas[["pathway", "pathway_name", "delta_means", "q_value"]],
        on="pathway", how="inner",
    )
    return merged if not merged.empty else None


# ── Print results ─────────────────────────────────────────────────────────────

def print_results(combined: pd.DataFrame):
    print("\n" + "=" * 70)
    print("BURDEN TEST RESULTS SUMMARY  (dNdScv pathway burden)")
    print("=" * 70)

    for cancer, grp in combined.groupby("cancer"):
        tested = grp.dropna(subset=["q_burden"])
        sig_both   = tested[(tested["q_value"]  < Q_THRESH) & (tested["q_burden"] < Q_THRESH)]
        sig_atlas  = tested[(tested["q_value"]  < Q_THRESH) & (tested["q_burden"] >= Q_THRESH)]
        sig_burden = tested[(tested["q_value"]  >= Q_THRESH) & (tested["q_burden"] < Q_THRESH)]

        print(f"\n{'─'*60}")
        print(f"  {cancer}  ({len(tested)} pathways tested)")
        print(f"  Both significant (q<{Q_THRESH}): {len(sig_both)}")
        print(f"  PathwayAtlas only:              {len(sig_atlas)}")
        print(f"  Burden only:                    {len(sig_burden)}")

        if not sig_both.empty:
            top = sig_both.nsmallest(5, "q_value")[
                ["pathway_name", "delta_means", "q_value", "q_burden",
                 "n_obs", "n_exp", "o_e_ratio"]
            ].copy()
            top["pathway_name"] = top["pathway_name"].str.split(" - Homo").str[0].str[:50]
            top["delta_means"]  = top["delta_means"].round(4)
            top["q_value"]      = top["q_value"].apply(lambda v: f"{v:.2e}")
            top["q_burden"]     = top["q_burden"].apply(lambda v: f"{v:.2e}")
            top["o_e_ratio"]    = top["o_e_ratio"].round(2)
            print(f"\n  Top pathways significant in BOTH (sorted by Atlas q):")
            print(top.to_string(index=False))

    print("\n" + "=" * 70)
    all_tested = combined.dropna(subset=["q_burden"])
    n_both   = ((all_tested["q_value"] < Q_THRESH) & (all_tested["q_burden"] < Q_THRESH)).sum()
    n_atlas  = ((all_tested["q_value"] < Q_THRESH) & (all_tested["q_burden"] >= Q_THRESH)).sum()
    n_burden = ((all_tested["q_value"] >= Q_THRESH) & (all_tested["q_burden"] < Q_THRESH)).sum()
    print(f"OVERALL  ({len(all_tested)} cancer×pathway pairs tested)")
    print(f"  Both significant  : {n_both}")
    print(f"  PathwayAtlas only : {n_atlas}  ← burden-neutral but pathogenicity-shifted")
    print(f"  Burden only       : {n_burden}")
    print("=" * 70 + "\n")


# ── Scatter plot ──────────────────────────────────────────────────────────────

def _delta_color(delta: float) -> str:
    return (COLOR_MAP.get("pathogenic", "#c0392b") if delta > 0
            else COLOR_MAP.get("benign", "#2980b9"))


def _color_legend_patches() -> list[mpatches.Patch]:
    return [
        mpatches.Patch(color=COLOR_MAP.get("pathogenic", "#c0392b"), label="Pathogenic (Δμ>0)"),
        mpatches.Patch(color=COLOR_MAP.get("benign", "#2980b9"), label="Benign (Δμ<0)"),
    ]


# ── Quadrant helpers (shared by ideas A / B / C) ─────────────────────────────

_QUAD_ORDER  = ["Both sig", "Atlas only", "Burden only", "Neither"]
_QUAD_COLORS = {
    "Both sig":    COLOR_MAP.get("significant",     "#7B5EA7"),  # purple
    "Atlas only":  COLOR_MAP.get("teal",            "#2AAFB5"),  # teal
    "Burden only": COLOR_MAP.get("non-significant", "#D97A2B"),  # orange
    "Neither":     COLOR_MAP.get("grey",            "#787A91"),  # grey
}


def _assign_quadrant(df: pd.DataFrame) -> pd.Series:
    sig_a = df["q_value"]  < Q_THRESH
    sig_b = df["q_burden"] < Q_THRESH
    return pd.Categorical(
        np.select(
            [sig_a & sig_b, sig_a & ~sig_b, ~sig_a & sig_b],
            ["Both sig", "Atlas only", "Burden only"],
            default="Neither",
        ),
        categories=_QUAD_ORDER,
        ordered=False,
    )


# ── Idea A: Δμ violin by significance class ───────────────────────────────────

def plot_delta_by_class(combined: pd.DataFrame):
    """Violin of delta_means split by the 4 significance quadrants (individual cancers only)."""
    df = combined[combined["cancer"] != "pan_cancer"].dropna(
        subset=["q_burden", "delta_means"]
    ).copy()
    df["quadrant"] = _assign_quadrant(df)

    fig, ax = plt.subplots(figsize=(7, 5))

    for i, quad in enumerate(_QUAD_ORDER):
        vals = df.loc[df["quadrant"] == quad, "delta_means"].values
        if len(vals) < 2:
            continue
        color = _QUAD_COLORS[quad]
        parts = ax.violinplot(vals, positions=[i], widths=0.65,
                              showmedians=True, showextrema=False)
        for pc in parts["bodies"]:
            pc.set_facecolor(color)
            pc.set_alpha(0.55)
            pc.set_edgecolor(color)
        parts["cmedians"].set_color("black")
        parts["cmedians"].set_linewidth(2.0)

    n_per = [len(df[df["quadrant"] == q]) for q in _QUAD_ORDER]
    ax.set_xticks(range(len(_QUAD_ORDER)))
    ax.set_xticklabels(
        [f"{q}\n(n={n})" for q, n in zip(_QUAD_ORDER, n_per)], fontsize=11
    )
    ax.set_ylabel("Δμ (pathogenic enrichment)", fontsize=12)
    ax.axhline(0, color="#888888", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    out = OUT_DIR / "delta_by_class.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Idea B: simplified scatter with labeled pathway examples ──────────────────

def plot_labeled_scatter(combined: pd.DataFrame):
    """Pan-cancer scatter, cleaned up with 2-3 labeled pathways per quadrant."""
    pan = combined[combined["cancer"] == "pan_cancer"].dropna(
        subset=["q_value", "q_burden"]
    ).copy()
    if pan.empty:
        return

    pan["quadrant"] = _assign_quadrant(pan)
    pan["x"] = -np.log10(pan["q_value"].clip(lower=1e-300))
    pan["y"] = -np.log10(pan["q_burden"].clip(lower=1e-300))

    fig, ax = plt.subplots(figsize=(7, 6))

    for quad in _QUAD_ORDER:
        sub = pan[pan["quadrant"] == quad]
        ax.scatter(sub["x"], sub["y"], c=_QUAD_COLORS[quad], s=40,
                   alpha=0.7, linewidths=0.3, edgecolors="white",
                   label=quad, zorder=3)

    thresh = -np.log10(Q_THRESH)
    ax.axvline(thresh, color="#888888", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.axhline(thresh, color="#888888", linewidth=0.8, linestyle="--", alpha=0.6)

    ax.set_xlabel("PathwayAtlas  −log₁₀(q)", fontsize=13)
    ax.set_ylabel("dNdScv burden  −log₁₀(q)", fontsize=13)
    ax.tick_params(axis="both", labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10, framealpha=0.85, loc="upper left")

    fig.tight_layout()
    out = OUT_DIR / "scatter_labeled.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Idea C: stacked bar of quadrant counts per cancer ─────────────────────────

def plot_quadrant_bar(combined: pd.DataFrame):
    """Horizontal stacked bar showing pathway count per quadrant, one bar per cancer."""
    df = combined[combined["cancer"] != "pan_cancer"].dropna(subset=["q_burden"]).copy()
    df["quadrant"] = _assign_quadrant(df)

    counts = (
        df.groupby(["cancer", "quadrant"]).size()
        .unstack(fill_value=0)
        .reindex(columns=_QUAD_ORDER, fill_value=0)
    )
    counts = counts.loc[
        (counts["Both sig"] + counts["Atlas only"]).sort_values().index
    ]

    fig, ax = plt.subplots(figsize=(7, 6))
    left = np.zeros(len(counts))
    for quad in ["Neither", "Burden only", "Atlas only", "Both sig"]:
        vals = counts[quad].values
        ax.barh(counts.index, vals, left=left,
                color=_QUAD_COLORS[quad], label=quad,
                edgecolor="white", linewidth=0.4)
        left += vals

    ax.set_xlabel("Number of pathways tested", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=10)
    ax.legend(fontsize=10, loc="lower right", framealpha=0.85)

    fig.tight_layout()
    out = OUT_DIR / "quadrant_bar.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Plot 1: Δμ distribution split by burden significance ──────────────────────

def plot_burden_delta_distribution(combined: pd.DataFrame):
    """KDE of Δμ grouped by burden significance — mirrors the PathwayAtlas significance figure."""
    df = combined[combined["cancer"] != "pan_cancer"].dropna(
        subset=["q_burden", "delta_means"]
    ).copy()
    if df.empty:
        return

    sig_pos = df[(df["q_burden"] < Q_THRESH) & (df["delta_means"] > 0)]
    sig_neg = df[(df["q_burden"] < Q_THRESH) & (df["delta_means"] <= 0)]
    not_sig = df[df["q_burden"] >= Q_THRESH]

    x_range = np.linspace(df["delta_means"].min() - 0.02,
                          df["delta_means"].max() + 0.02, 500)

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, sub, color in [
        (f"Pathogenic (Sig), N={len(sig_pos)}", sig_pos, COLOR_MAP.get("pathogenic", "#CB7673")),
        (f"Benign (Sig), N={len(sig_neg)}",     sig_neg, COLOR_MAP.get("benign",     "#447D68")),
        (f"Not Significant, N={len(not_sig)}", not_sig, COLOR_MAP.get("grey",        "#787A91")),
    ]:
        if len(sub) < 2:
            continue
        kde = gaussian_kde(sub["delta_means"], bw_method=0.3)
        y = kde(x_range)
        ax.fill_between(x_range, y, alpha=0.45, color=color)
        ax.plot(x_range, y, color=color, linewidth=1.5, label=label)

    ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xlabel("Δμ", fontsize=13)
    ax.set_ylabel("Density", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10, framealpha=0.85)

    fig.tight_layout()
    out = OUT_DIR / "burden_delta_distribution.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Plot 2: pathway size distribution by significance class ───────────────────

def plot_pathway_size_distribution(combined: pd.DataFrame):
    """KDE of pathway size (n_pathway_genes) by significance class, pan-cancer."""
    pan = combined[combined["cancer"] == "pan_cancer"].dropna(subset=["q_burden"]).copy()
    if pan.empty:
        return

    pan["quadrant"] = _assign_quadrant(pan)
    cap = pan["n_pathway_genes"].quantile(0.98)
    x_range = np.linspace(0, cap, 400)

    fig, ax = plt.subplots(figsize=(7, 5))
    for quad in _QUAD_ORDER:
        sub = pan[pan["quadrant"] == quad]["n_pathway_genes"].values
        if len(sub) < 3:
            continue
        kde = gaussian_kde(sub, bw_method=0.4)
        y = kde(x_range)
        ax.fill_between(x_range, y, alpha=0.4, color=_QUAD_COLORS[quad])
        ax.plot(x_range, y, color=_QUAD_COLORS[quad], linewidth=1.5,
                label=f"{quad} (n={len(sub)})")

    ax.set_xlabel("Pathway size (number of genes)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10, framealpha=0.85)

    fig.tight_layout()
    out = OUT_DIR / "pathway_size_distribution.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Plot 3: mutation density distribution by significance class ───────────────

def plot_mutation_density_distribution(combined: pd.DataFrame):
    """KDE of mutation density (n_obs / n_covered_genes) by significance class, individual cancers."""
    df = combined[combined["cancer"] != "pan_cancer"].dropna(subset=["q_burden"]).copy()
    df["mut_density"] = df["n_obs"] / df["n_covered_genes"].replace(0, np.nan)
    df = df.dropna(subset=["mut_density"])
    df["quadrant"] = _assign_quadrant(df)

    cap = df["mut_density"].quantile(0.97)
    df["mut_density"] = df["mut_density"].clip(upper=cap)
    x_range = np.linspace(0, cap, 400)

    fig, ax = plt.subplots(figsize=(7, 5))
    for quad in _QUAD_ORDER:
        sub = df[df["quadrant"] == quad]["mut_density"].values
        if len(sub) < 3:
            continue
        kde = gaussian_kde(sub, bw_method=0.4)
        y = kde(x_range)
        ax.fill_between(x_range, y, alpha=0.4, color=_QUAD_COLORS[quad])
        ax.plot(x_range, y, color=_QUAD_COLORS[quad], linewidth=1.5,
                label=f"{quad} (n={len(sub)})")

    ax.set_xlabel("Mutation density (observed missense / covered genes)", fontsize=11)
    ax.set_ylabel("Density", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10, framealpha=0.85)

    fig.tight_layout()
    out = OUT_DIR / "mutation_density_distribution.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Plot 4: per-pathway capture bar across cancers ────────────────────────────

_SELECTED_PATHWAYS = [
    # Both sig in pan-cancer — classic cancer signaling
    "hsa04010",  # MAPK signaling pathway
    "hsa04012",  # ErbB signaling pathway
    "hsa04151",  # PI3K-Akt signaling pathway
    "hsa04310",  # Wnt signaling pathway
    "hsa04068",  # FoxO signaling pathway
    "hsa04350",  # TGF-beta signaling pathway
    "hsa04390",  # Hippo signaling pathway
    "hsa04630",  # JAK-STAT signaling pathway
    "hsa04064",  # NF-kappa B signaling pathway
    "hsa03082",  # ATP-dependent chromatin remodeling
    "hsa03083",  # Polycomb repressive complex
    "hsa04120",  # Ubiquitin mediated proteolysis
    # Atlas only in pan-cancer — pathogenic signal without excess mutations
    "hsa03030",  # DNA replication
    "hsa03410",  # Base excision repair
    "hsa00514",  # Other types of O-glycan biosynthesis (unexpected)
    "hsa04122",  # Sulfur relay system (tiny, unexpected)
    "hsa05310",  # Asthma (unexpected)
    "hsa00330",  # Arginine and proline metabolism
    # Burden only in pan-cancer — likely passengers
    "hsa04740",  # Olfactory transduction (classic passenger)
    "hsa04066",  # HIF-1 signaling pathway
    "hsa04340",  # Hedgehog signaling pathway
    "hsa04610",  # Complement and coagulation cascades
    "hsa04612",  # Antigen processing and presentation
    "hsa03460",  # Fanconi anemia pathway
    "hsa05144",  # Malaria (unexpected)
    "hsa04721",  # Synaptic vesicle cycle (unexpected)
    "hsa04622",  # RIG-I-like receptor signaling
]

_PANEL_CANCERS = [
    "pan_cancer", "ucec", "skcm", "luad", "stad",
    "coadread", "coad", "lusc", "brca", "hnsc",
]


def plot_pathway_capture_bar(combined: pd.DataFrame):
    """
    Horizontal stacked bar: rows = selected pathways, x = # panel cancers in
    which the pathway was captured by atlas-only / burden-only / both / neither.
    """
    df = combined[
        combined["cancer"].isin(_PANEL_CANCERS) &
        combined["pathway"].isin(_SELECTED_PATHWAYS)
    ].dropna(subset=["q_burden"]).copy()
    if df.empty:
        return

    df["quadrant"] = _assign_quadrant(df)

    name_map = (
        df[["pathway", "pathway_name"]].drop_duplicates()
        .set_index("pathway")["pathway_name"]
        .str.split(" - Homo").str[0]
    )
    counts = (
        df.groupby(["pathway", "quadrant"], observed=False).size()
        .unstack(fill_value=0)
        .reindex(columns=_QUAD_ORDER, fill_value=0)
    )
    
    counts = counts.reset_index()
    counts["pathway_label"] = counts["pathway"].map(lambda p: name_map.get(p, p))

    counts["_sort_val"] = counts["Both sig"] + counts["Atlas only"]
    counts = counts.sort_values("_sort_val", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 9))
    left = np.zeros(len(counts))
    for quad in ["Neither", "Burden only", "Atlas only", "Both sig"]:
        if quad not in counts.columns:
            continue
        vals = counts[quad].values
        ax.barh(counts.index, vals, left=left,
                color=_QUAD_COLORS[quad], label=quad,
                edgecolor="white", linewidth=0.4)
        left += vals

    ax.set_xlabel(f"Number of cancers (out of {len(_PANEL_CANCERS)})", fontsize=12)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", labelsize=9)
    ax.legend(fontsize=10, loc="lower right", framealpha=0.85)
    ax.set_title("Pathway capture across cancers\n(pan-cancer + 9 cohorts)", fontsize=13)

    fig.tight_layout()
    out = OUT_DIR / "pathway_capture_bar.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Original scatter plot ──────────────────────────────────────────────────────

def plot_scatter(
    df: pd.DataFrame,
    cancer_name: str,
    ax: plt.Axes | None = None,
    figure_stem: str | None = None,
    show_legend: bool = True,
):
    plot_df = df.dropna(subset=["q_value", "q_burden"]).copy()
    if plot_df.empty:
        return

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7, 6))

    x = -np.log10(plot_df["q_value"].clip(lower=1e-300))
    y = -np.log10(plot_df["q_burden"].clip(lower=1e-300))
    colors = plot_df["delta_means"].apply(_delta_color)

    ax.scatter(x, y, c=colors, s=45, alpha=0.7, linewidths=0.3, edgecolors="white")

    thresh = -np.log10(Q_THRESH)
    ax.axvline(thresh, color="#888888", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.axhline(thresh, color="#888888", linewidth=0.8, linestyle="--", alpha=0.6)

    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() > 5:
        r = np.corrcoef(x[finite], y[finite])[0, 1]
        ax.text(0.97, 0.04, f"r = {r:.2f}", transform=ax.transAxes,
                fontsize=12, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.85, ec="#CCCCCC"))

    n_both   = ((x > thresh) & (y > thresh)).sum()
    n_atlas  = ((x > thresh) & (y <= thresh)).sum()
    n_burden = ((x <= thresh) & (y > thresh)).sum()
    ax.text(0.03, 0.97,
        f"Both sig: {n_both}\nAtlas only: {n_atlas}\nBurden only: {n_burden}",
        transform=ax.transAxes, fontsize=10, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.80, ec="#CCCCCC"))

    plot_df = plot_df.copy()
    plot_df["neg_log10_q_atlas"]  = x.values
    plot_df["neg_log10_q_burden"] = y.values
    plot_df["_rank"] = (x + y).values
    top_df = plot_df.nlargest(15, "_rank")[
        ["pathway", "pathway_name", "delta_means", "q_value", "q_burden",
         "neg_log10_q_atlas", "neg_log10_q_burden",
         "n_obs", "n_exp", "o_e_ratio"]
    ].copy()
    top_df["pathway_name"] = top_df["pathway_name"].str.split(" - Homo").str[0]

    if standalone and figure_stem:
        top_df.to_csv(OUT_DIR / f"{figure_stem}.csv", index=False)
        print(f"  → {OUT_DIR / (figure_stem + '.csv')}")

    ax.set_xlabel("PathwayAtlas  −log₁₀(q)", fontsize=13)
    ax.set_ylabel("dNdScv burden  −log₁₀(q)", fontsize=13)
    ax.tick_params(axis="both", labelsize=12)
    ax.set_title(cancer_name, fontsize=14)
    ax.spines[["top", "right"]].set_visible(False)

    if show_legend and standalone:
        fig.legend(handles=_color_legend_patches(), fontsize=11, loc="lower center",
                   ncol=2, framealpha=0.85, bbox_to_anchor=(0.5, 0.02))

    if standalone:
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        stem = figure_stem or f"scatter_{cancer_name}"
        out = OUT_DIR / f"{stem}.png"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading KEGG filtered pathway metadata…")
    with open(FILTERED_KEGG_PATHWAY_METADATA_FILE, "rb") as f:
        pathway_meta = pickle.load(f)
    print(f"  {len(pathway_meta)} filtered pathways")

    print("Loading dNdScv RefCDS symbol set…")
    refcds = load_refcds_symbols()
    if not refcds:
        print("No dNdScv results found in results/dndscv/. Run run_dndscv.R first.")
        return
    print(f"  {len(refcds)} RefCDS genes")

    print("Mapping KEGG pathway genes → HGNC symbols…")
    kegg_to_symbol = build_kegg_to_symbol(pathway_meta, refcds)

    # Cancers: those with both a dNdScv result and a PathwayAtlas result
    dndscv_cancers = {Path(f).stem for f in glob.glob(str(DNDSCV_RESULTS_P / "*.csv"))}
    atlas_cancers  = {Path(f).stem for f in glob.glob(str(Path(FILTERED_RESULTS_DISTANCES_P) / "*.csv"))}
    cancers = sorted(dndscv_cancers & atlas_cancers)
    print(f"\n{len(cancers)} cancer types with both dNdScv + PathwayAtlas results")

    all_merged = []
    for cancer in cancers:
        burden = run_burden_one_cancer(cancer, pathway_meta, kegg_to_symbol)
        if burden is None:
            print(f"  {cancer}: no dNdScv data — skipped")
            continue
        merged = merge_with_atlas(burden, cancer)
        if merged is None or merged.empty:
            print(f"  {cancer}: no overlap with PathwayAtlas — skipped")
            continue
        all_merged.append(merged)
        n_tested = burden["p_burden"].notna().sum()
        print(f"  {cancer}: {n_tested} pathways tested, {len(merged)} matched to PathwayAtlas")

    if not all_merged:
        print("No results produced.")
        return

    combined = pd.concat(all_merged, ignore_index=True)
    combined.to_csv(OUT_DIR / "burden_results.csv", index=False)
    print(f"\nSaved full results → {OUT_DIR / 'burden_results.csv'}")

    print_results(combined)

    # Pan-cancer scatter
    print("Plotting pan-cancer scatter…")
    pan = combined[combined["cancer"] == "pan_cancer"].copy()
    if not pan.empty:
        plot_scatter(pan, "pan_cancer", figure_stem="scatter_pan_cancer")

    # Panel: top 9 individual cancers by PathwayAtlas significant pathways
    indiv = combined[combined["cancer"] != "pan_cancer"].copy()
    top_cancers = (
        indiv[indiv["q_value"] < Q_THRESH]
        .groupby("cancer").size()
        .nlargest(9).index.tolist()
    )

    if top_cancers:
        print(f"Plotting panel for: {top_cancers}")
        fig, axes = plt.subplots(3, 3, figsize=(16, 14))
        for ax in axes.flatten():
            ax.set_visible(False)
        for i, cancer in enumerate(top_cancers):
            ax = axes.flatten()[i]
            ax.set_visible(True)
            plot_scatter(indiv[indiv["cancer"] == cancer], cancer, ax=ax, show_legend=False)
        fig.suptitle(
            "PathwayAtlas Signal vs dNdScv Mutation Burden\n"
            "(top 9 cancers by PathwayAtlas significant pathways)",
            fontsize=16, fontweight="bold",
        )
        fig.legend(handles=_color_legend_patches(), fontsize=11, loc="lower center",
                   ncol=2, framealpha=0.85, bbox_to_anchor=(0.5, 0.02))
        fig.tight_layout(rect=(0, 0.06, 1, 0.95))
        out_panel = OUT_DIR / "scatter_panel_top9.png"
        fig.savefig(out_panel, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  → {out_panel}")

        panel_rows = []
        for cancer in top_cancers:
            sub = indiv[indiv["cancer"] == cancer].dropna(subset=["q_burden"]).copy()
            sub["neg_log10_q_atlas"]  = -np.log10(sub["q_value"].clip(lower=1e-300))
            sub["neg_log10_q_burden"] = -np.log10(sub["q_burden"].clip(lower=1e-300))
            sub["_rank"] = sub["neg_log10_q_atlas"] + sub["neg_log10_q_burden"]
            top = sub.nlargest(10, "_rank")[
                ["cancer", "pathway", "pathway_name", "delta_means",
                 "q_value", "q_burden", "n_obs", "n_exp", "o_e_ratio"]
            ].copy()
            top["pathway_name"] = top["pathway_name"].str.split(" - Homo").str[0]
            panel_rows.append(top)
        pd.concat(panel_rows).to_csv(OUT_DIR / "scatter_panel_top9.csv", index=False)
        print(f"  → {OUT_DIR / 'scatter_panel_top9.csv'}")

    # Plot 1–4: new burden analysis figures
    print("Plotting burden Δμ distribution…")
    plot_burden_delta_distribution(combined)

    print("Plotting pathway size distribution…")
    plot_pathway_size_distribution(combined)

    print("Plotting mutation density distribution…")
    plot_mutation_density_distribution(combined)

    print("Plotting pathway capture bar…")
    plot_pathway_capture_bar(combined)

    # Idea A: Δμ violin by significance class
    print("Plotting Δμ by significance class…")
    plot_delta_by_class(combined)

    # Idea B: simplified labeled scatter (pan_cancer)
    print("Plotting simplified labeled scatter…")
    plot_labeled_scatter(combined)

    # Idea C: stacked quadrant bar per cancer
    print("Plotting quadrant stacked bar…")
    plot_quadrant_bar(combined)

    print("Done.")


if __name__ == "__main__":
    main()
