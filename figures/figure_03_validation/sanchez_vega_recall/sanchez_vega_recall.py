"""
Sanchez-Vega et al. (2018) Recall Analysis
===========================================
Gold standard: Sanchez-Vega et al. Cell 2018 (PMC6070353)
    "Oncogenic Signaling Pathways in The Cancer Genome Atlas"
    Supplementary Table S4 – Pathway level sheet
    (binary: sample × 10 canonical pathways)

For each (cancer_type, SV_pathway) pair where the alteration frequency
exceeds FREQ_THRESHOLD, we ask: does PathwayAtlas find the corresponding
KEGG pathway significant (q < Q_THRESH, delta_means > 0)?

MYC and NRF2 are plotted with the closest KEGG proxy pathways retained in the
filtered PathwayAtlas results.

Inputs
------
  figures/figure_03_validation/sanchez_vega_recall/NIHMS957693-supplement-8.xlsx
      "Pathway level" sheet: SAMPLE_BARCODE × {Cell Cycle, HIPPO, MYC, NOTCH,
       NRF2, PI3K, RTK RAS, TP53, TGF-Beta, WNT}
  data/cbio_raw/patients_clinical_data/*pan_can_atlas_2018.csv
      PatientId → CANCER_TYPE_ACRONYM
  results/filtered_distances/*.csv
      PathwayAtlas results per cancer type

Outputs
-------
  sv_alteration_freq.csv       – alteration freq per (cancer, sv_pathway)
  sv_recall_matrix.csv         – recall status per (cancer, sv_pathway)
  sv_recall_rates.csv          – per-pathway recall fraction X/N
  sv_recall_heatmap.png        – main heatmap figure
    sv_recall_panel.png          – recall summary panel by pathway
  sv_recall_bar.png            – summary bar chart
"""

from pathlib import Path
import sys
import glob

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "figures" / "figure_03_validation" / "consensus"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import BoundaryNorm, ListedColormap

from definitions import (
    FILTERED_RESULTS_DISTANCES_P, FIGURES_P,
    COLOR_MAP, set_paper_palette,
)
from mappings import s2_cancer_to_mine, pathway_name_to_hsa_ids

set_paper_palette()

# ── Config ────────────────────────────────────────────────────────────────────
HERE     = Path(__file__).parent
XLSX     = HERE / "NIHMS957693-supplement-8.xlsx"
OUT_DIR  = Path(FIGURES_P) / "figure_03_validation" / "sanchez_vega_recall"
OUT_DIR.mkdir(parents=True, exist_ok=True)

Q_THRESH     = 0.05
FREQ_THRESHOLD = 0.10   # SV pathway altered in ≥10 % of cancer-type samples → "expected"

SV_PATHWAY_TO_KEGG: dict[str, list[str] | None] = {
    "Cell Cycle": ["hsa04110", "hsa04115"],
    "HIPPO":      ["hsa04390"],
    "MYC":        pathway_name_to_hsa_ids["MYC"],
    "NOTCH":      ["hsa04330"],
    "NRF2":       pathway_name_to_hsa_ids["NRF2"],
    "PI3K":       ["hsa04151", "hsa04152", "hsa04068"],
    "RTK RAS":    ["hsa04012", "hsa04014", "hsa04010"],
    "TP53":       ["hsa04115"],
    "TGF-Beta":   ["hsa04350"],
    "WNT":        ["hsa04310"],
}

SV_PATHWAYS = list(SV_PATHWAY_TO_KEGG.keys())
SV_PLOTTED_PATHWAYS = [sv_path for sv_path, kegg_ids in SV_PATHWAY_TO_KEGG.items() if kegg_ids is not None]

# ── Status labels ─────────────────────────────────────────────────────────────
S_RECALLED  = "Recalled"
S_BENIGN    = "Found (benign)"
S_MISSED    = "Missed"
S_ABSENT    = "Not in analysis"
S_NA        = "No KEGG mapping"
S_LOW       = ""                  # below frequency threshold (white)

STATUS_COLORS = {
    S_RECALLED: "#2d7d46",
    S_BENIGN:   "#5b8ac9",
    S_MISSED:   "#c94040",
    S_ABSENT:   "#cccccc",
    S_NA:       "#e8e8e8",
    S_LOW:      "#f9f9f9",
}

# ── Load Sanchez-Vega pathway-level table ─────────────────────────────────────

def load_sv_pathways() -> pd.DataFrame:
    """Returns DataFrame: index=SAMPLE_BARCODE, cols=SV pathway names (binary)."""
    df = pd.read_excel(XLSX, sheet_name="Pathway level", skiprows=0)
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns={"SAMPLE_BARCODE": "sample"})
    df = df.set_index("sample")
    # keep only the 10 SV pathway columns
    keep = [c for c in SV_PATHWAYS if c in df.columns]
    return df[keep].astype(float)


# ── Build sample → cancer-type acronym mapping ────────────────────────────────

def load_cancer_map() -> dict[str, str]:
    """Returns {patient_id (TCGA-XX-XXXX): CANCER_TYPE_ACRONYM}."""
    clinical_files = glob.glob(
        str(PROJECT_ROOT / "data/cbio_raw/patients_clinical_data/*pan_can_atlas_2018.csv")
    )
    frames = []
    for f in clinical_files:
        try:
            df = pd.read_csv(f, usecols=["PatientId", "CANCER_TYPE_ACRONYM"])
            frames.append(df.dropna())
        except Exception:
            continue
    combined = pd.concat(frames, ignore_index=True).drop_duplicates("PatientId")
    return dict(zip(combined["PatientId"], combined["CANCER_TYPE_ACRONYM"]))


# ── Compute per-cancer alteration frequencies ─────────────────────────────────

def compute_freq(sv: pd.DataFrame, cancer_map: dict[str, str]) -> pd.DataFrame:
    """
    Returns DataFrame: index=TCGA_acronym, cols=SV_pathway, values=fraction altered.
    Also adds a 'PANCAN' row (all samples pooled).
    """
    # Trim sample barcode to patient level (TCGA-XX-XXXX)
    sv = sv.copy()
    sv.index = sv.index.str.rsplit("-", n=1).str[0]   # drop last "-01"/"-11" suffix
    sv["cancer_type"] = sv.index.map(cancer_map)
    sv = sv.dropna(subset=["cancer_type"])

    freq = sv.groupby("cancer_type")[SV_PATHWAYS].mean()

    # Pan-cancer row
    pancan = sv[SV_PATHWAYS].mean().rename("PANCAN")
    freq = pd.concat([freq, pancan.to_frame().T])
    return freq


# ── Load PathwayAtlas results ─────────────────────────────────────────────────

_atlas_cache: dict[str, pd.DataFrame] = {}

def load_atlas(cancer_file: str) -> pd.DataFrame | None:
    if cancer_file in _atlas_cache:
        return _atlas_cache[cancer_file]
    p = Path(FILTERED_RESULTS_DISTANCES_P) / f"{cancer_file}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, on_bad_lines="skip")
    df.columns = df.columns.str.strip()
    df["delta_means"] = pd.to_numeric(df["delta_means"], errors="coerce")
    df["q_value"]     = pd.to_numeric(df["q_value"],     errors="coerce")
    df = df.dropna(subset=["delta_means", "q_value"])
    _atlas_cache[cancer_file] = df
    return df


def classify_kegg(kegg_ids: list[str], atlas: pd.DataFrame) -> str:
    hits = atlas[atlas["pathway"].isin(kegg_ids)]
    if hits.empty:
        return S_ABSENT
    sig = hits[hits["q_value"] < Q_THRESH]
    if sig.empty:
        return S_MISSED
    if (sig["delta_means"] > 0).any():
        return S_RECALLED
    return S_BENIGN


# ── Build recall matrix ───────────────────────────────────────────────────────

def build_recall_matrix(freq: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (status_df, freq_df) both indexed by cancer_type, columns=SV_pathway.
    status_df contains status strings; freq_df contains float frequencies.
    """
    status_rows, freq_rows = {}, {}

    # Build reverse map: TCGA_acronym → our file name (add PANCAN)
    cancer_to_file = {k: v for k, v in s2_cancer_to_mine.items() if v is not None}
    cancer_to_file["PANCAN"] = "pan_cancer"

    for tcga_code, row in freq.iterrows():
        file_name = cancer_to_file.get(str(tcga_code))
        atlas = load_atlas(file_name) if file_name else None

        if tcga_code != "PANCAN" and atlas is None:
            continue

        status_row = {}
        freq_row   = {}
        for sv_path in SV_PATHWAYS:
            f = float(row.get(sv_path, 0.0))
            freq_row[sv_path] = f
            kegg_ids = SV_PATHWAY_TO_KEGG[sv_path]
            if kegg_ids is None:
                status_row[sv_path] = S_NA
            elif f < FREQ_THRESHOLD:
                status_row[sv_path] = S_LOW
            elif atlas is None:
                status_row[sv_path] = S_ABSENT
            else:
                status_row[sv_path] = classify_kegg(kegg_ids, atlas)

        status_rows[str(tcga_code)] = status_row
        freq_rows[str(tcga_code)]   = freq_row

    status_df = pd.DataFrame(status_rows).T
    freq_df   = pd.DataFrame(freq_rows).T
    return status_df, freq_df


# ── Recall rates ──────────────────────────────────────────────────────────────

def recall_rates(status_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sv_path in SV_PATHWAYS:
        col = status_df[sv_path]
        n_recalled = (col == S_RECALLED).sum()
        n_benign   = (col == S_BENIGN).sum()
        n_missed   = (col == S_MISSED).sum()
        n_denom    = n_recalled + n_benign + n_missed
        recall_frac = n_recalled / n_denom if n_denom > 0 else float("nan")
        rows.append({
            "sv_pathway":   sv_path,
            "has_kegg":     SV_PATHWAY_TO_KEGG[sv_path] is not None,
            "n_recalled":   n_recalled,
            "n_benign":     n_benign,
            "n_missed":     n_missed,
            "n_denom":      n_denom,
            "recall_frac":  recall_frac,
        })
    return pd.DataFrame(rows).sort_values("recall_frac", ascending=False, na_position="last")


# ── Plot 1: Heatmap ───────────────────────────────────────────────────────────

STATUS_ORDER = [S_RECALLED, S_BENIGN, S_MISSED, S_ABSENT, S_NA, S_LOW]
STATUS_NUM   = {s: i for i, s in enumerate(STATUS_ORDER)}


def plot_heatmap(status_df: pd.DataFrame, freq_df: pd.DataFrame, recall_df: pd.DataFrame):
    # Sort rows: PANCAN first, then alphabetically
    cancer_order = ["PANCAN"] + sorted([c for c in status_df.index if c != "PANCAN"])
    status_df = status_df.reindex(cancer_order)
    freq_df   = freq_df.reindex(cancer_order)

    # Column order: by recall rate, restricted to KEGG-mappable pathways
    recall_df = recall_df[recall_df["has_kegg"]].copy()
    col_order = recall_df["sv_pathway"].tolist()
    status_df = status_df[col_order]
    freq_df   = freq_df[col_order]

    num_matrix = status_df.map(lambda s: STATUS_NUM.get(s, STATUS_NUM[S_LOW]))

    cmap_colors = [STATUS_COLORS[s] for s in STATUS_ORDER]
    cmap = ListedColormap(cmap_colors)
    bounds = np.arange(-0.5, len(STATUS_ORDER) + 0.5)
    norm = BoundaryNorm(bounds, cmap.N)

    n_rows = len(cancer_order)
    n_cols = len(col_order)
    fig_w = max(10, n_cols * 1.1)
    fig_h = max(8,  n_rows * 0.38)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    ax.pcolormesh(num_matrix.values, cmap=cmap, norm=norm)

    # Grid
    ax.set_xticks(np.arange(n_cols + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_rows + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Axis labels
    ax.set_xticks(np.arange(n_cols) + 0.5)
    ax.set_xticklabels(col_order, rotation=35, ha="right", fontsize=13)
    ax.set_yticks(np.arange(n_rows) + 0.5)
    ax.set_yticklabels(cancer_order, fontsize=11)

    # Legend
    legend_patches = [
        mpatches.Patch(color=STATUS_COLORS[S_RECALLED], label=f"Recalled (q<{Q_THRESH}, Δμ>0)"),
        mpatches.Patch(color=STATUS_COLORS[S_BENIGN],   label="Found (benign direction)"),
        mpatches.Patch(color=STATUS_COLORS[S_MISSED],   label=f"Missed (q≥{Q_THRESH})"),
        mpatches.Patch(color=STATUS_COLORS[S_ABSENT],   label="KEGG pathway not in analysis"),
        mpatches.Patch(color=STATUS_COLORS[S_NA],       label="No KEGG mapping"),
        mpatches.Patch(color=STATUS_COLORS[S_LOW],      label=f"SV alteration freq <{FREQ_THRESHOLD*100:.0f}%"),
    ]
    ax.legend(handles=legend_patches, loc="upper center",
              bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=11,
              frameon=True, fancybox=True)

    # Overall recall
    all_statuses = status_df.values.flatten()
    n_rec = (all_statuses == S_RECALLED).sum()
    n_den = np.isin(all_statuses, [S_RECALLED, S_BENIGN, S_MISSED]).sum()
    ax.set_title(
        f"PathwayAtlas Recall of Sanchez-Vega et al. (2018) Canonical Pathways\n"
        f"(Cell 2018, PMC6070353)   —   "
        f"Overall recall: {n_rec}/{n_den} = {n_rec/n_den:.1%}  "
        f"(q<{Q_THRESH}, Δμ>0,  SV freq ≥{FREQ_THRESHOLD*100:.0f}%)",
        fontsize=14, pad=14, fontweight="bold",
    )
    ax.set_xlabel("Sanchez-Vega canonical pathway", fontsize=13, labelpad=10)
    ax.set_ylabel("Cancer type (TCGA code)", fontsize=13, labelpad=8)

    fig.tight_layout()
    out = OUT_DIR / "sv_recall_heatmap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


def plot_recall_panel(recall_df: pd.DataFrame):
    df = recall_df[recall_df["has_kegg"]].copy()

    fig, ax = plt.subplots(figsize=(4.2, max(3.5, len(df) * 0.45)))
    rec = df.set_index("sv_pathway")
    y = np.arange(len(rec))
    values = rec["recall_frac"].fillna(0).values
    labels = [f"{int(r['n_recalled'])}/{int(r['n_denom'])}" for _, r in rec.iterrows()]

    ax.barh(y, values, color="#2d7d46", alpha=0.8, height=0.65)
    ax.set_xlim(0, 1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(rec.index.tolist(), fontsize=11)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"], fontsize=10)
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_title("Per-pathway recall", fontsize=13, pad=8)
    ax.spines[["top", "right"]].set_visible(False)

    for i, (val, lbl) in enumerate(zip(values, labels)):
        ax.text(val + 0.03, i, lbl, va="center", fontsize=9, color="#333333")

    fig.tight_layout()
    out = OUT_DIR / "sv_recall_panel.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Plot 2: Summary bar chart ─────────────────────────────────────────────────

def plot_bar(recall_df: pd.DataFrame):
    df = recall_df[recall_df["has_kegg"]].copy().reset_index(drop=True)
    n = len(df)

    fig, ax = plt.subplots(figsize=(max(7, n * 0.85), 5))
    x = np.arange(n)
    values = df["recall_frac"].fillna(0).values
    colors = [
        "#f4a261" if f > 0.5 else
        "#e76f51" if f > 0.25 else
        "#f7c59f"
        for f in values
    ]

    ax.bar(x, values, color=colors, alpha=0.9, width=0.68)

    for j, row in df.iterrows():
        lbl = f"{int(row['n_recalled'])}/{int(row['n_denom'])}"
        ax.text(j, row["recall_frac"] + 0.03, lbl, ha="center", va="bottom", fontsize=11, color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(df["sv_pathway"].values, rotation=90, fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(f"Recall fraction  (PathwayAtlas q<{Q_THRESH}, Δμ>0)", fontsize=13)
    ax.tick_params(axis="y", labelsize=12)
    ax.axhline(0.5, color="#888888", linestyle="--", linewidth=1.0, alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        "Recall of Sanchez-Vega et al. (2018) Canonical Pathways by PathwayAtlas\n"
        f"(8 KEGG-mappable pathways; SV freq ≥{FREQ_THRESHOLD*100:.0f}%; X/N = recalled / analysed)",
        fontsize=14, pad=40,
    )
    fig.tight_layout()
    out = OUT_DIR / "sv_recall_bar.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading Sanchez-Vega pathway-level data…")
    sv = load_sv_pathways()
    print(f"  {len(sv)} samples, {len(sv.columns)} pathways")

    print("Loading cancer-type map from clinical data…")
    cancer_map = load_cancer_map()
    print(f"  {len(cancer_map)} patients mapped")

    print("Computing per-cancer alteration frequencies…")
    freq = compute_freq(sv, cancer_map)
    freq.to_csv(OUT_DIR / "sv_alteration_freq.csv")
    print(f"  {len(freq)} cancer types (incl. PANCAN)")
    print("\nAlteration frequencies (%):")
    print((freq * 100).round(1).to_string())

    print("\nBuilding recall matrix…")
    status_df, freq_df = build_recall_matrix(freq)
    status_df.to_csv(OUT_DIR / "sv_recall_matrix.csv")

    recall_df = recall_rates(status_df)
    recall_df.to_csv(OUT_DIR / "sv_recall_rates.csv", index=False)

    print("\nPer-pathway recall (KEGG-mappable pathways only):")
    print(recall_df[recall_df["has_kegg"]][
        ["sv_pathway", "n_recalled", "n_denom", "recall_frac"]
    ].to_string(index=False))

    all_statuses = status_df.values.flatten()
    n_rec = (all_statuses == S_RECALLED).sum()
    n_den = np.isin(all_statuses, [S_RECALLED, S_BENIGN, S_MISSED]).sum()
    print(f"\nOverall recall: {n_rec}/{n_den} = {n_rec/n_den:.1%}")

    print("\nPlotting heatmap…")
    plot_heatmap(status_df, freq_df, recall_df)

    print("Plotting recall panel…")
    plot_recall_panel(recall_df)

    print("Plotting bar chart…")
    plot_bar(recall_df)

    print("Done.")


if __name__ == "__main__":
    main()
