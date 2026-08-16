"""
p17_gene_set_permutation.py
Gene-Set Permutation Test (size- and protein-length-controlled) — Pan-Cancer only

Why effect-size comparison, not significance counts
----------------------------------------------------
Counting "significant hits" (q < 0.05) fails here: pan-cancer has 2.8M mutations,
so the Wasserstein bootstrap detects a genome-wide cancer enrichment signal in ANY
gene set large enough to be well-covered. Random atlases score just as many (or more)
"significant" hits than the real KEGG atlas.

The correct question is: do KEGG pathway groupings produce LARGER Wasserstein distances
(stronger effect sizes) than size-and-length-matched random gene sets?

Algorithm
---------
1. Load the 217 filtered KEGG pathways and their pan-cancer Wasserstein distances.
2. Build protein-length bins (6 quantile bins over all KEGG genes).
3. For each of D permutation iterations:
   a. For each of the 217 KEGG pathways, draw a size- and bin-matched random gene set.
   b. Compute the raw Wasserstein distance between the random pathway's background
      distribution and the pan-cancer cancer mutations (NO bootstrap needed).
   c. Skip uncovered random pathways (zero pan-cancer mutations in those genes).
4. Compare per-pathway KEGG distance to the distribution of matched random distances.
5. Output
   - histogram / violin: KEGG distances vs all random distances (pooled)
   - per-pathway scatter: KEGG distance vs mean(random)
   - CSV: per-pathway summary + per-iteration mean random distance

Usage
-----
  python p17_gene_set_permutation.py                            # defaults
  python p17_gene_set_permutation.py --n_permutations 1000
  python p17_gene_set_permutation.py --n_permutations 5        # quick test
"""

import argparse
import os
import pickle
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from definitions import (
    CBIO_CANCER_MUTATIONS_P,
    FIGURES_P,
    FILTERED_RESULTS_DISTANCES_P,
    KEGG_GENE_SCORES_P,
    KEGG_GENES_P,
    KEGG_PATHWAY_METADATA_FILE,
    NUMBER_OF_BINS,
    COLOR_MAP,
)
from distance_utils import get_bg_histogram_after_pssm, get_wasserstein_distance

AXIS_FONT_SIZE = 12

# ── Configuration defaults ────────────────────────────────────────────────────
N_LENGTH_BINS = 6       # Quantile bins for protein length
N_PERMUTATIONS = 100    # Number of permutation iterations
CANCER_FILE = "pan_cancer.csv"
RANDOM_SEED = 42


# ── Data-loading helpers ──────────────────────────────────────────────────────

def load_filtered_pathways() -> tuple[pd.DataFrame, dict[str, set[str]]]:
    """Return (results_df with wasserstein_distance, pathway_id -> gene set)."""
    results_path = os.path.join(FILTERED_RESULTS_DISTANCES_P, CANCER_FILE)
    results_df = pd.read_csv(results_path)

    with open(KEGG_PATHWAY_METADATA_FILE, "rb") as f:
        pathway_metadata = pickle.load(f)

    pathways: dict[str, set[str]] = {}
    for _, row in results_df.iterrows():
        pw_id = row["pathway"]
        meta = pathway_metadata.get(pw_id)
        if isinstance(meta, dict):
            pathways[pw_id] = set(meta.get("genes_ids", []))

    print(f"  Loaded {len(pathways)} filtered pathways.")
    return results_df, pathways


_GENE_LENGTHS_CACHE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".p17_gene_lengths_cache.pkl"
)


def _load_gene_lengths() -> dict[str, int]:
    """
    Load gene lengths from a fast disk cache if available, otherwise scan all
    KEGG gene pickles and write the cache for next time.
    """
    if os.path.exists(_GENE_LENGTHS_CACHE):
        print("  Loading gene lengths from disk cache …")
        with open(_GENE_LENGTHS_CACHE, "rb") as f:
            gene_lengths = pickle.load(f)
        print(f"  Loaded {len(gene_lengths)} gene lengths from cache.")
        return gene_lengths

    print("  Building gene-length cache (first run — takes ~7 min) …")
    gene_lengths: dict[str, int] = {}
    for fname in tqdm(
        [f for f in os.listdir(KEGG_GENES_P) if f.endswith(".pickle")],
        desc="  Reading gene pickles",
        leave=False,
    ):
        fpath = os.path.join(KEGG_GENES_P, fname)
        try:
            with open(fpath, "rb") as pf:
                data = pickle.load(pf)
            k_id = data.get("kegg_id") if isinstance(data, dict) else getattr(data, "kegg_id", None)
            aa_seq = data.get("aa_seq") if isinstance(data, dict) else getattr(data, "aa_seq", None)
            if k_id and aa_seq:
                gene_lengths[k_id] = len(aa_seq)
        except Exception:
            continue

    with open(_GENE_LENGTHS_CACHE, "wb") as f:
        pickle.dump(gene_lengths, f)
    print(f"  Cached {len(gene_lengths)} gene lengths → {_GENE_LENGTHS_CACHE}")
    return gene_lengths


def build_gene_bins(
    n_bins: int = N_LENGTH_BINS,
) -> tuple[dict[str, int], dict[int, list[str]], np.ndarray]:
    """
    Load gene lengths and assign each gene to one of n_bins quantile-based
    protein-length bins.  Results are derived from a disk cache on re-runs.

    Returns gene_to_bin, bin_to_genes, bin_edges.
    """
    gene_lengths = _load_gene_lengths()
    print(f"  {len(gene_lengths)} gene lengths loaded.")

    lengths = np.array(list(gene_lengths.values()))
    bin_edges = np.quantile(lengths, np.linspace(0, 1, n_bins + 1))
    bin_edges[-1] += 1.0  # include max value in last bin

    gene_to_bin: dict[str, int] = {}
    bin_to_genes: dict[int, list[str]] = defaultdict(list)

    for gene_id, length in gene_lengths.items():
        bin_idx = min(int(np.searchsorted(bin_edges[1:], length, side="left")), n_bins - 1)
        gene_to_bin[gene_id] = bin_idx
        bin_to_genes[bin_idx].append(gene_id)

    for b in range(n_bins):
        print(f"    Bin {b}: [{int(bin_edges[b])}, {int(bin_edges[b+1])}) aa  "
              f"→  {len(bin_to_genes[b])} genes")

    return gene_to_bin, bin_to_genes, bin_edges


class GeneBgScoreCache:
    """
    Lazy-loading cache of per-gene background score DataFrames.
    Files: KEGG_GENE_SCORES_P/hsa_XXXXX.csv  ↔  gene ID hsa:XXXXX
    """
    def __init__(self, gene_scores_dir: str) -> None:
        self._dir = gene_scores_dir
        self._cache: dict[str, pd.DataFrame] = {}
        self._paths: dict[str, str] = {}
        for fname in os.listdir(gene_scores_dir):
            if fname.endswith(".csv"):
                gene_id = fname[:-4].replace("_", ":", 1)
                self._paths[gene_id] = os.path.join(gene_scores_dir, fname)

    def __contains__(self, gene_id: str) -> bool:
        return gene_id in self._paths

    def get(self, gene_id: str) -> pd.DataFrame | None:
        if gene_id not in self._paths:
            return None
        if gene_id not in self._cache:
            try:
                self._cache[gene_id] = pd.read_csv(
                    self._paths[gene_id],
                    usecols=["KeggId", "Ref", "Alt", "pathogenic_prob"],
                )
            except Exception:
                return None
        return self._cache[gene_id]

    def available_genes(self) -> set[str]:
        return set(self._paths.keys())


def load_pan_cancer_mutations() -> pd.DataFrame:
    """Load pan-cancer mutations (KeggId, pathogenic_prob only)."""
    print("  Loading pan-cancer cancer mutations …")
    cancer_path = os.path.join(CBIO_CANCER_MUTATIONS_P, CANCER_FILE)
    cancer_df = pd.read_csv(cancer_path, usecols=["KeggId", "pathogenic_prob"])
    print(f"  {len(cancer_df):,} mutations across {cancer_df['KeggId'].nunique():,} genes.")
    return cancer_df


# ── Core computation ──────────────────────────────────────────────────────────

def sample_matched_pathway(
    pathway_genes: set[str],
    gene_to_bin: dict[str, int],
    bin_to_genes: dict[int, list[str]],
    rng: np.random.Generator,
) -> set[str]:
    """
    Draw a size-matched random gene set mirroring the protein-length bin
    distribution of *pathway_genes*, excluding original pathway genes.
    """
    bin_dist: Counter = Counter(
        gene_to_bin[g] for g in pathway_genes if g in gene_to_bin
    )
    random_genes: set[str] = set()
    for bin_idx, count in bin_dist.items():
        pool = [
            g for g in bin_to_genes[bin_idx]
            if g not in pathway_genes and g not in random_genes
        ]
        if pool:
            n_draw = min(count, len(pool))
            random_genes.update(rng.choice(pool, size=n_draw, replace=False).tolist())
    return random_genes


def compute_wasserstein(
    gene_set: set[str],
    bg_cache: GeneBgScoreCache,
    cancer_df: pd.DataFrame,
    bins: int = NUMBER_OF_BINS,
) -> float | None:
    """
    Compute the raw Wasserstein distance between a gene set's background
    distribution and its pan-cancer mutations.  No bootstrap — fast.

    Returns None if the gene set has no coverage (zero pan-cancer mutations)
    or no background scores.
    """
    # Background histogram (PSSM-weighted)
    bg_dfs = [bg_cache.get(g) for g in gene_set if g in bg_cache]
    bg_dfs = [d for d in bg_dfs if d is not None]
    if not bg_dfs:
        return None
    bg_df = pd.concat(bg_dfs, ignore_index=True)
    bg_hist, bin_edges = get_bg_histogram_after_pssm(bg_df, bins=bins)
    if bg_hist.sum() == 0:
        return None

    # Cancer histogram (raw counts)
    cancer_subset = cancer_df[cancer_df["KeggId"].isin(gene_set)]
    if len(cancer_subset) == 0:
        return None
    counts, _ = np.histogram(
        cancer_subset["pathogenic_prob"].dropna().values,
        bins=np.linspace(0, 1, bins + 1),
    )
    if counts.sum() == 0:
        return None
    cancer_hist = counts.astype(float) / counts.sum()

    return get_wasserstein_distance(bg_hist, cancer_hist, bin_edges)


# ── Main permutation loop ─────────────────────────────────────────────────────

def run_permutation_test(
    pathways: dict[str, set[str]],
    gene_to_bin: dict[str, int],
    bin_to_genes: dict[int, list[str]],
    bg_cache: GeneBgScoreCache,
    cancer_df: pd.DataFrame,
    n_permutations: int,
) -> dict[str, list[float]]:
    """
    Run *n_permutations* matched-permutation iterations.

    Returns pw_id -> [random_distance_iter_1, ..., random_distance_iter_D]
    (only iterations where the random pathway was covered are included).
    """
    rng = np.random.default_rng(RANDOM_SEED)
    random_dists: dict[str, list[float]] = defaultdict(list)
    pathway_ids = list(pathways.keys())

    for d in tqdm(range(n_permutations), desc="Permutation iterations"):
        n_covered = 0
        for pw_id in pathway_ids:
            random_genes = sample_matched_pathway(
                pathways[pw_id], gene_to_bin, bin_to_genes, rng
            )
            dist = compute_wasserstein(random_genes, bg_cache, cancer_df)
            if dist is not None:
                random_dists[pw_id].append(dist)
                n_covered += 1
        tqdm.write(
            f"  Iter {d+1:>{len(str(n_permutations))}}/{n_permutations}: "
            f"{n_covered}/{len(pathway_ids)} random pathways covered"
        )

    return dict(random_dists)


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_results(
    results_df: pd.DataFrame,
    random_dists: dict[str, list[float]],
    output_dir: str,
    n_permutations: int,
) -> None:
    """
    Two-panel figure:
      Left  — violin: KEGG distances vs pooled random distances
      Right — scatter: per-pathway KEGG distance vs mean(random)
    """
    # Align KEGG distances to the pathways that have random-permutation data
    pw_ids_with_data = [pw for pw in results_df["pathway"] if pw in random_dists]
    kegg_dists = (
        results_df.set_index("pathway").loc[pw_ids_with_data, "wasserstein_distance"].values
    )
    random_means = np.array([np.mean(random_dists[pw]) for pw in pw_ids_with_data])
    all_random = np.concatenate([random_dists[pw] for pw in pw_ids_with_data])

    n_kegg_wins = int(np.sum(kegg_dists > random_means))
    pct_kegg_wins = 100 * n_kegg_wins / len(kegg_dists)
    overall_mean_kegg = kegg_dists.mean()
    overall_mean_rand = all_random.mean()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Violin ───────────────────────────────────────────────────────────────
    ax = axes[0]
    parts = ax.violinplot(
        [kegg_dists, all_random],
        positions=[0, 1],
        showmedians=True,
        showextrema=True,
    )
    colors = [COLOR_MAP["significant"], COLOR_MAP["non-significant"]]
    for pc, c in zip(parts["bodies"], colors):
        pc.set_facecolor(c)
        pc.set_alpha(0.75)
    for key in ["cmedians", "cmins", "cmaxes", "cbars"]:
        if key in parts:
            parts[key].set_color(COLOR_MAP["grey"])

    ax.set_xticks([0, 1])
    ax.set_xticklabels([
        f"KEGG atlas\n(n={len(kegg_dists)})",
        f"Random matched\n(n={len(all_random):,})",
    ], fontsize=AXIS_FONT_SIZE)
    ax.set_ylabel("Wasserstein distance", fontsize=AXIS_FONT_SIZE)
    ax.set_title(
        f"Effect-size comparison\n"
        f"KEGG mean={overall_mean_kegg:.4f}   Random mean={overall_mean_rand:.4f}",
        fontsize=AXIS_FONT_SIZE,
    )

    # ── Scatter: per-pathway KEGG vs mean(random) ─────────────────────────
    ax = axes[1]
    lims = (
        min(kegg_dists.min(), random_means.min()) * 0.95,
        max(kegg_dists.max(), random_means.max()) * 1.05,
    )
    ax.plot(lims, lims, "--", color=COLOR_MAP["grey"], linewidth=1, label="y = x")

    sig_mask = kegg_dists > random_means
    ax.scatter(
        random_means[sig_mask], kegg_dists[sig_mask],
        color=COLOR_MAP["significant"], alpha=0.7, s=30,
        label=f"KEGG > random ({n_kegg_wins})",
    )
    ax.scatter(
        random_means[~sig_mask], kegg_dists[~sig_mask],
        color=COLOR_MAP["non-significant"], alpha=0.5, s=30,
        label=f"KEGG ≤ random ({len(kegg_dists) - n_kegg_wins})",
    )
    ax.set_xlabel("Mean random matched distance", fontsize=AXIS_FONT_SIZE)
    ax.set_ylabel("KEGG pathway distance", fontsize=AXIS_FONT_SIZE)
    ax.set_title(
        f"Per-pathway comparison  ({pct_kegg_wins:.0f}% of KEGG > random)",
        fontsize=AXIS_FONT_SIZE,
    )
    ax.legend(fontsize=AXIS_FONT_SIZE - 1)
    ax.set_xlim(lims)
    ax.set_ylim(lims)

    plt.tight_layout()

    os.makedirs(output_dir, exist_ok=True)
    tag = f"n{n_permutations}"
    for ext in ("pdf", "png"):
        path = os.path.join(output_dir, f"gene_set_permutation_{tag}.{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=150)
        print(f"  Saved figure → {path}")
    plt.close(fig)

    # ── CSV summary ───────────────────────────────────────────────────────────
    summary_rows = []
    for pw_id in pw_ids_with_data:
        row = results_df.loc[results_df["pathway"] == pw_id].iloc[0]
        rd = random_dists[pw_id]
        kegg_d = row["wasserstein_distance"]
        summary_rows.append({
            "pathway": pw_id,
            "pathway_name": row.get("pathway_name", ""),
            "kegg_distance": kegg_d,
            "random_mean": np.mean(rd),
            "random_std": np.std(rd),
            "random_median": np.median(rd),
            "kegg_gt_random_mean": int(kegg_d > np.mean(rd)),
            "empirical_p": (np.sum(np.array(rd) >= kegg_d) + 1) / (len(rd) + 1),
            "n_random_iters": len(rd),
        })
    summary_df = pd.DataFrame(summary_rows)
    csv_path = os.path.join(output_dir, f"gene_set_permutation_{tag}.csv")
    summary_df.to_csv(csv_path, index=False)
    print(f"  Saved data   → {csv_path}")

    return summary_df


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Gene-Set Permutation Test — effect-size comparison (pan-cancer only)"
    )
    parser.add_argument("--n_permutations", type=int, default=N_PERMUTATIONS)
    parser.add_argument("--n_length_bins", type=int, default=N_LENGTH_BINS)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(FIGURES_P, "p17_gene_set_permutation"),
    )
    args = parser.parse_args()

    print("=" * 60)
    print("Gene-Set Permutation Test (effect-size) — Pan-Cancer")
    print(f"  n_permutations : {args.n_permutations}")
    print(f"  n_length_bins  : {args.n_length_bins}")
    print(f"  output_dir     : {args.output_dir}")
    print("=" * 60)

    print("\n[1/5] Loading filtered pathways …")
    results_df, pathways = load_filtered_pathways()

    print("\n[2/5] Building protein-length bins …")
    gene_to_bin, bin_to_genes, _ = build_gene_bins(n_bins=args.n_length_bins)

    print("\n[3/5] Indexing gene background score files …")
    bg_cache = GeneBgScoreCache(KEGG_GENE_SCORES_P)
    available = bg_cache.available_genes()
    print(f"  Background scores available for {len(available):,} genes.")
    filtered_bin_to_genes = {
        b: [g for g in genes if g in available]
        for b, genes in bin_to_genes.items()
    }

    print("\n[4/5] Loading pan-cancer mutations …")
    cancer_df = load_pan_cancer_mutations()

    print("\n[5/5] Running permutation iterations …")
    random_dists = run_permutation_test(
        pathways, gene_to_bin, filtered_bin_to_genes,
        bg_cache, cancer_df, args.n_permutations,
    )

    # ── Summary statistics ────────────────────────────────────────────────────
    pw_with_data = [pw for pw in results_df["pathway"] if pw in random_dists]
    kegg_dists = results_df.set_index("pathway").loc[pw_with_data, "wasserstein_distance"].values
    random_means = np.array([np.mean(random_dists[pw]) for pw in pw_with_data])

    n_kegg_wins = int(np.sum(kegg_dists > random_means))
    print("\n" + "=" * 60)
    print("Results summary")
    print(f"  Pathways compared           : {len(pw_with_data)}")
    print(f"  Mean KEGG distance          : {kegg_dists.mean():.5f}")
    print(f"  Mean random distance        : {random_means.mean():.5f}")
    print(f"  KEGG > mean(random)         : {n_kegg_wins} / {len(pw_with_data)} "
          f"({100*n_kegg_wins/len(pw_with_data):.1f}%)")
    print("=" * 60)

    print("\nGenerating figures …")
    plot_results(results_df, random_dists, args.output_dir, args.n_permutations)


if __name__ == "__main__":
    main()
