from pathlib import Path
import os
import sys
import glob
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import (
    RESULTS_DISTANCES_P,
    KEGG_PATHWAY_SCORES_P,
    CBIO_CANCER_MUTATIONS_P,
    KEGG_PATHWAY_METADATA_FILE,
    FIGURES_P,
    set_paper_palette,
)
from distance_utils import (
    get_bg_histogram_after_pssm,
    get_cancer_histogram,
    get_delta_means,
    get_delta_median,
)


set_paper_palette()


def _load_pathway_metadata(pathway_id: str):
    if not os.path.exists(KEGG_PATHWAY_METADATA_FILE):
        return None
    import pickle

    with open(KEGG_PATHWAY_METADATA_FILE, "rb") as f:
        metadata = pickle.load(f)
    return metadata.get(pathway_id)


def _find_cancer_files():
    return sorted(glob.glob(os.path.join(CBIO_CANCER_MUTATIONS_P, "*.csv")))


def _find_pathway_files():
    return sorted(glob.glob(os.path.join(KEGG_PATHWAY_SCORES_P, "*.csv")))


def _load_original_distance_pathways():
    """Return the set of pathway IDs that appear in the original results-distance CSVs."""
    pathway_ids = set()
    distance_files = sorted(glob.glob(os.path.join(RESULTS_DISTANCES_P, "*.csv")))

    for distance_file in distance_files:
        try:
            df = pd.read_csv(distance_file, nrows=0)
        except Exception:
            continue

        if len(df.columns) == 0:
            continue

        id_col = df.columns[0]
        try:
            id_values = pd.read_csv(distance_file, usecols=[id_col])[id_col].dropna().astype(str)
        except Exception:
            continue

        pathway_ids.update(id_values.str.strip())

    print(f"[INFO] Loaded {len(pathway_ids)} pathway IDs from original results distances")
    return pathway_ids


def compare_delta_mean_vs_median(cancer_limit=None, pathway_limit=None, save_prefix="median_vs_mean"):
    cancer_files = _find_cancer_files()
    pathway_files = _find_pathway_files()
    original_pathway_ids = _load_original_distance_pathways()

    pathway_files = [
        path
        for path in pathway_files
        if os.path.splitext(os.path.basename(path))[0] in original_pathway_ids
    ]
    print(f"[INFO] Filtered to {len(pathway_files)} pathway files present in original results distances")

    if cancer_limit is not None:
        cancer_files = cancer_files[:cancer_limit]
    if pathway_limit is not None:
        pathway_files = pathway_files[:pathway_limit]

    print(f"[INFO] cancers: {len(cancer_files)}, pathways: {len(pathway_files)}")

    rows = []
    for cancer_path in cancer_files:
        cancer_file = os.path.basename(cancer_path)
        cancer_df = pd.read_csv(cancer_path, usecols=["KeggId", "pathogenic_prob"])
        cancer_df["pathogenic_prob"] = pd.to_numeric(cancer_df["pathogenic_prob"], errors="coerce")
        cancer_df = cancer_df.dropna(subset=["KeggId", "pathogenic_prob"])

        for pathway_path in pathway_files:
            pathway_id = os.path.splitext(os.path.basename(pathway_path))[0]

            if pathway_id not in original_pathway_ids:
                continue

            entry = _load_pathway_metadata(pathway_id)
            if not isinstance(entry, dict):
                continue

            pathway_df = pd.read_csv(pathway_path, usecols=["KeggId", "Ref", "Alt", "pathogenic_prob"])
            pathway_df["pathogenic_prob"] = pd.to_numeric(pathway_df["pathogenic_prob"], errors="coerce")
            pathway_df = pathway_df.dropna(subset=["KeggId", "Ref", "Alt", "pathogenic_prob"])

            bg_hist, bin_edges = get_bg_histogram_after_pssm(pathway_df)
            cancer_hist = get_cancer_histogram(pathway_id, cancer_file)

            if np.sum(bg_hist) == 0 or np.sum(cancer_hist) == 0:
                continue

            delta_mean = get_delta_means(bg_hist, cancer_hist, bin_edges)
            delta_median = get_delta_median(bg_hist, cancer_hist, bin_edges)

            if np.isnan(delta_mean) or np.isnan(delta_median):
                continue

            rows.append({
                "cancer_type": os.path.splitext(cancer_file)[0],
                "pathway_id": pathway_id,
                "pathway_name": entry.get("pathway_name", pathway_id),
                "delta_means": delta_mean,
                "delta_median": delta_median,
                "difference": delta_median - delta_mean,
            })

    if not rows:
        print("[WARN] No comparable pathway/cancer pairs were found.")
        return None

    df = pd.DataFrame(rows)

    out_dir = Path(FIGURES_P) / "figure_02_statistics" / "median"
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{save_prefix}_summary.csv"
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved summary to {csv_path}")

    return df


def main():
    parser = argparse.ArgumentParser(description="Compare delta means and delta median across cancer/pathway pairs.")
    parser.add_argument("--cancer-limit", type=int, default=None, help="Limit the number of cancer files to process.")
    parser.add_argument("--pathway-limit", type=int, default=None, help="Limit the number of pathway files to process.")
    parser.add_argument("--prefix", default="median_vs_mean", help="Output filename prefix.")
    args = parser.parse_args()

    compare_delta_mean_vs_median(
        cancer_limit=args.cancer_limit,
        pathway_limit=args.pathway_limit,
        save_prefix=args.prefix,
    )


if __name__ == "__main__":
    main()