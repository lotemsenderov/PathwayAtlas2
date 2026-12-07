from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
from pathlib import Path

ROOT_P = Path(__file__).resolve().parents[3]
if str(ROOT_P) not in sys.path:
	sys.path.insert(0, str(ROOT_P))

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
import seaborn as sns

from definitions import (
	FILTERED_KEGG_PATHWAY_METADATA_FILE,
	KEGG_PATHWAY_METADATA_FILE,
	FIGURES_P,
	COLOR_MAP,
	RESULTS_DISTANCES_P,
)


def resolve_metadata_path(prefer_filtered: bool = True) -> str:
	if prefer_filtered and os.path.exists(FILTERED_KEGG_PATHWAY_METADATA_FILE):
		return FILTERED_KEGG_PATHWAY_METADATA_FILE
	return KEGG_PATHWAY_METADATA_FILE


def load_pathway_gene_sets(metadata_path: str) -> dict[str, set[str]]:
	"""Load KEGG pathway gene sets and keep only real pathways."""
	with open(metadata_path, "rb") as f:
		metadata: dict = pickle.load(f)

	pathway_gene_sets: dict[str, set[str]] = {}
	for pathway_id, entry in metadata.items():
		if not isinstance(entry, dict):
			continue
		if entry.get("type") != "pathway":
			continue
		genes = set(entry.get("genes_ids", []))
		if genes:
			pathway_gene_sets[str(pathway_id)] = genes

	return pathway_gene_sets


def load_pathway_names(metadata_path: str) -> dict[str, str]:
	"""Load full KEGG pathway names for real pathways."""
	with open(metadata_path, "rb") as f:
		metadata: dict = pickle.load(f)

	pathway_names: dict[str, str] = {}
	for pathway_id, entry in metadata.items():
		if not isinstance(entry, dict):
			continue
		if entry.get("type") != "pathway":
			continue
		name = entry.get("name")
		if name:
			pathway_names[str(pathway_id)] = str(name).split(" - Homo")[0]

	return pathway_names


def load_effect_profiles(result_dir: str, valid_pathways: set[str]) -> pd.DataFrame:
	"""Build a pathway x cancer delta-means matrix from RESULTS_DISTANCES_P."""
	csv_files = sorted(glob.glob(os.path.join(result_dir, "*.csv")))
	if not csv_files:
		raise FileNotFoundError(f"No result CSV files found in {result_dir}")

	series_list: list[pd.Series] = []
	for csv_path in csv_files:
		cancer_name = os.path.splitext(os.path.basename(csv_path))[0]
		# Exclude pan-cancer aggregate profile from pairwise effect vectors.
		name_l = cancer_name.lower().replace("-", "_")
		if name_l in {"pan_cancer", "pancancer", "pan-cancer"}:
			continue
		df = pd.read_csv(csv_path)
		if "pathway" not in df.columns or "delta_means" not in df.columns:
			continue

		df = df.drop_duplicates(subset="pathway", keep="first").copy()
		df["pathway"] = df["pathway"].astype(str)
		df["delta_means"] = pd.to_numeric(df["delta_means"], errors="coerce")
		series = df.set_index("pathway")["delta_means"].rename(cancer_name)
		series_list.append(series)

	if not series_list:
		raise ValueError(f"No usable delta_means columns found in {result_dir}")

	effect_df = pd.concat(series_list, axis=1)
	effect_df = effect_df.loc[effect_df.index.intersection(valid_pathways)]
	effect_df = effect_df.sort_index()

	effect_df = effect_df.loc[effect_df.notna().any(axis=1)]
	if effect_df.empty:
		raise ValueError("No pathways with delta_means data remained after filtering")

	return effect_df


def normalized_l2_similarity(x: np.ndarray, y: np.ndarray, min_shared: int = 2) -> tuple[float, float, int]:
	"""Return (similarity, normalized_l2_distance, shared_cancers).

	Only cancers where both pathways have a finite delta-means score are used in the
	L2 calculation. If one pathway is missing the score for a cancer, that cancer is
	excluded from the pairwise distance.
	"""
	valid = np.isfinite(x) & np.isfinite(y)
	shared = int(valid.sum())
	if shared < min_shared:
		return np.nan, np.nan, shared

	x_shared = x[valid]
	y_shared = y[valid]
	diff = x_shared - y_shared
	x_norm = float(np.sqrt(np.mean(x_shared * x_shared)))
	y_norm = float(np.sqrt(np.mean(y_shared * y_shared)))
	denom = x_norm + y_norm
	if denom == 0:
		return 1.0, 0.0, shared
	normalized_l2 = float(np.sqrt(np.mean(diff * diff)) / denom)
	similarity = float(1.0 - normalized_l2)
	return similarity, normalized_l2, shared


def compute_effect_matrix(effect_df: pd.DataFrame, min_shared: int = 2) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
	"""Compute effect similarity, raw normalized L2 distance, and shared-cancer count matrices."""
	pathway_ids = list(effect_df.index)
	values = effect_df.to_numpy(dtype=float)
	n = len(pathway_ids)

	effect_sim = np.eye(n, dtype=float)
	effect_dist = np.zeros((n, n), dtype=float)
	shared_counts = np.zeros((n, n), dtype=int)

	for i in range(n):
		xi = values[i]
		for j in range(i + 1, n):
			sim, dist, shared = normalized_l2_similarity(xi, values[j], min_shared=min_shared)
			effect_sim[i, j] = effect_sim[j, i] = sim
			effect_dist[i, j] = effect_dist[j, i] = dist
			shared_counts[i, j] = shared_counts[j, i] = shared

	effect_sim_df = pd.DataFrame(effect_sim, index=pathway_ids, columns=pathway_ids)
	effect_dist_df = pd.DataFrame(effect_dist, index=pathway_ids, columns=pathway_ids)
	shared_df = pd.DataFrame(shared_counts, index=pathway_ids, columns=pathway_ids)
	return effect_sim_df, effect_dist_df, shared_df


def compute_overlap_matrix(pathway_gene_sets: dict[str, set[str]], pathway_ids: list[str]) -> pd.DataFrame:
	"""Compute the pairwise overlap coefficient: |A∩B| / min(|A|, |B|)."""
	n = len(pathway_ids)
	overlap = np.eye(n, dtype=float)

	for i in range(n):
		genes_i = pathway_gene_sets[pathway_ids[i]]
		for j in range(i + 1, n):
			genes_j = pathway_gene_sets[pathway_ids[j]]
			shared = len(genes_i & genes_j)
			denom = min(len(genes_i), len(genes_j))
			value = float(shared / denom) if denom else np.nan
			overlap[i, j] = overlap[j, i] = value

	return pd.DataFrame(overlap, index=pathway_ids, columns=pathway_ids)


def save_matrix(matrix: pd.DataFrame, path: str) -> None:
	matrix.to_csv(path)


def plot_matrix(matrix: pd.DataFrame, output_path: str, title: str, cmap: str, vmin: float | None = None, vmax: float | None = None) -> None:
	if matrix.empty:
		return

	plt.figure(figsize=(max(10, min(0.25 * len(matrix.columns) + 6, 40)), max(8, min(0.25 * len(matrix.index) + 5, 35))))
	ax = sns.heatmap(matrix, cmap=cmap, vmin=vmin, vmax=vmax, square=False, cbar_kws={"label": title})
	ax.set_title(title)
	ax.tick_params(axis="x", labelrotation=90, labelsize=6)
	ax.tick_params(axis="y", labelsize=6)
	plt.tight_layout()
	plt.savefig(output_path, dpi=300, bbox_inches="tight")
	plt.savefig(Path(output_path).with_suffix(".pdf"), dpi=300, bbox_inches="tight")
	plt.close()


def plot_distribution(matrix: pd.DataFrame, output_path: str, title: str, bins: int = 40) -> None:
	"""Plot the distribution of upper-triangle, off-diagonal matrix values."""
	if matrix.empty or matrix.shape[0] < 2:
		return

	values = matrix.to_numpy(dtype=float)
	upper = values[np.triu_indices_from(values, k=1)]
	upper = upper[np.isfinite(upper)]
	if upper.size == 0:
		return

	plt.figure(figsize=(8, 5))
	sns.histplot(upper, bins=bins, kde=True, color="#4C72B0", edgecolor="white")
	plt.title(title)
	plt.xlabel("Value")
	plt.ylabel("Count")
	plt.tight_layout()
	plt.savefig(output_path, dpi=300, bbox_inches="tight")
	plt.savefig(Path(output_path).with_suffix(".pdf"), dpi=300, bbox_inches="tight")
	plt.close()


def build_interesting_pairs(
	effect_matrix: pd.DataFrame,
	overlap_matrix: pd.DataFrame,
	shared_cancer_matrix: pd.DataFrame,
	pathway_names: dict[str, str],
) -> pd.DataFrame:
	contrast = effect_matrix - overlap_matrix
	rows = []
	pathway_ids = list(contrast.index)

	for i, pid_i in enumerate(pathway_ids):
		for j in range(i + 1, len(pathway_ids)):
			pid_j = pathway_ids[j]
			rows.append(
				{
					"pathway_a": pid_i,
					"pathway_b": pid_j,
					"pathway_a_name": pathway_names.get(pid_i, pid_i),
					"pathway_b_name": pathway_names.get(pid_j, pid_j),
					"shared_cancers": int(shared_cancer_matrix.loc[pid_i, pid_j]),
					"effect_similarity": effect_matrix.loc[pid_i, pid_j],
					"overlap_fraction": overlap_matrix.loc[pid_i, pid_j],
					"contrast": contrast.loc[pid_i, pid_j],
				}
			)

	pairs_df = pd.DataFrame(rows)
	if not pairs_df.empty:
		pairs_df["_enough_shared"] = pairs_df["shared_cancers"] >= 2
		pairs_df = pairs_df.sort_values(
			["_enough_shared", "contrast", "effect_similarity"],
			ascending=[False, False, False],
		).drop(columns=["_enough_shared"]).reset_index(drop=True)
	return pairs_df


def main() -> None:
	parser = argparse.ArgumentParser(description="Compute pathway effect and overlap similarity matrices.")
	parser.add_argument("--metadata-file", default=None, help="Pathway metadata pickle. Defaults to filtered metadata if present.")
	parser.add_argument("--results-dir", default=RESULTS_DISTANCES_P, help="Directory containing per-cancer delta_means CSVs.")
	parser.add_argument("--output-dir", default=os.path.join(FIGURES_P, "figure_04_prioritization", "effect_vs_similarity"), help="Directory for matrix CSVs and plots.")
	parser.add_argument("--min-shared-cancers", type=int, default=2, help="Minimum shared cancers needed to compare two pathways in effect space.")
	parser.add_argument("--no-plots", action="store_true", help="Only write CSV matrices, skip figures.")
	args = parser.parse_args()

	os.makedirs(args.output_dir, exist_ok=True)

	metadata_path = args.metadata_file or resolve_metadata_path()
	pathway_gene_sets = load_pathway_gene_sets(metadata_path)
	pathway_names = load_pathway_names(metadata_path)
	if not pathway_gene_sets:
		raise ValueError(f"No pathway gene sets could be loaded from {metadata_path}")

	effect_df = load_effect_profiles(args.results_dir, set(pathway_gene_sets.keys()))
	pathway_ids = [pid for pid in effect_df.index if pid in pathway_gene_sets]
	pathway_gene_sets = {pid: pathway_gene_sets[pid] for pid in pathway_ids}
	effect_df = effect_df.loc[pathway_ids]

	effect_matrix, effect_distance_matrix, shared_cancer_matrix = compute_effect_matrix(
		effect_df,
		min_shared=args.min_shared_cancers,
	)
	overlap_matrix = compute_overlap_matrix(pathway_gene_sets, list(effect_matrix.index))
	contrast_matrix = effect_matrix - overlap_matrix

	save_matrix(effect_matrix, os.path.join(args.output_dir, "pathway_effect_similarity_matrix.csv"))
	save_matrix(effect_distance_matrix, os.path.join(args.output_dir, "pathway_effect_normalized_l2_matrix.csv"))
	save_matrix(shared_cancer_matrix, os.path.join(args.output_dir, "pathway_effect_shared_cancers_matrix.csv"))
	save_matrix(overlap_matrix, os.path.join(args.output_dir, "pathway_overlap_fraction_matrix.csv"))
	save_matrix(contrast_matrix, os.path.join(args.output_dir, "pathway_effect_minus_overlap_matrix.csv"))

	top_pairs = build_interesting_pairs(effect_matrix, overlap_matrix, shared_cancer_matrix, pathway_names)
	top_pairs.to_csv(os.path.join(args.output_dir, "pathway_interesting_pairs.csv"), index=False)

	cmap_minus = mcolors.LinearSegmentedColormap.from_list(
        "_spec", [COLOR_MAP.get("non-significant", "#D97A2B"), COLOR_MAP.get("yellow", "#E8C84A"), COLOR_MAP.get("purple", "#7B5EA7")]
    )

	if not args.no_plots:
		plot_matrix(
			effect_matrix,
			os.path.join(args.output_dir, "pathway_effect_similarity_heatmap.png"),
			"Pathway Effect Similarity",
			cmap="viridis",
			vmin=0.0,
			vmax=1.0,
		)
		plot_matrix(
			overlap_matrix,
			os.path.join(args.output_dir, "pathway_overlap_fraction_heatmap.png"),
			"Pathway Overlap Fraction",
			cmap="mako",
			vmin=0.0,
			vmax=1.0,
		)
		plot_matrix(
			contrast_matrix,
			os.path.join(args.output_dir, "pathway_effect_minus_overlap_heatmap.png"),
			"Effect Similarity Minus Overlap",
			cmap=cmap_minus,
			vmin=-1.0,
			vmax=1.0,
		)
		plot_distribution(
			effect_matrix,
			os.path.join(args.output_dir, "pathway_effect_similarity_distribution.png"),
			"Distribution of Pathway Effect Similarities",
		)
		plot_distribution(
			overlap_matrix,
			os.path.join(args.output_dir, "pathway_overlap_fraction_distribution.png"),
			"Distribution of Pathway Overlap Fractions",
		)
		plot_distribution(
			contrast_matrix,
			os.path.join(args.output_dir, "pathway_effect_minus_overlap_distribution.png"),
			"Distribution of Effect Minus Overlap",
		)

	print(f"Loaded {len(pathway_ids)} pathways from {metadata_path}")
	print(f"Loaded {effect_df.shape[1]} cancer distance profiles from {args.results_dir}")
	print(f"Saved matrices and reports to {args.output_dir}")


if __name__ == "__main__":
	main()
