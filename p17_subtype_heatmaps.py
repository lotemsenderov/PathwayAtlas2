# Per-cancer-type heatmaps comparing pathway-level delta_means between the
# general cohort and its histological subtypes.
#
# Data sources:
#   FILTERED_RESULTS_DISTANCES_P/<cancer>.csv        - general cohort, used to pick the
#                                                       top hits and as the first heatmap column
#   HIST_SPLIT_DISTANCES_P/<cancer>_<subtype>.csv    - one column per subtype
#
# One panel per general cancer type that has subtype data (currently brca, stad, ucec).
# Rows = all significant pathways (q_value < SIG_Q_THRESHOLD) for that cancer type,
# ranked by q_value. Color = delta_means (diverging red/green). Cell text = coverage %
# (num_covered_genes / num_genes), when available.

import os
import math
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import Normalize, LinearSegmentedColormap
from p16_cytoscape_gene_pathogenicity_visualization import short_pathway_name
from definitions import *

SIG_Q_THRESHOLD = 0.05

# Row height per pathway, used to scale figure height to however many significant
# pathways a panel ends up with.
ROW_HEIGHT_IN = 0.35

# Gamma < 1 stretches values near zero into a larger share of the color range,
# so small delta_means differences are visible instead of being washed out near white.
DELTA_MEANS_GAMMA = 0.4

# low delta_means -> benign, high delta_means -> pathogenic
DELTA_MEANS_CMAP = LinearSegmentedColormap.from_list(
    "benign_pathogenic", [COLOR_MAP["benign"], "#FFFFFF", COLOR_MAP["pathogenic"]]
)


class TwoSlopePowerNorm(Normalize):
    """Diverging color norm with a power-law curve on each side of vcenter.

    Like TwoSlopeNorm, but instead of mapping values to color linearly, it maps
    |value - vcenter| through value**gamma first. With gamma < 1 this expands the
    region near vcenter, making small deltas show up as visibly non-white rather
    than collapsing to indistinguishable shades near the center.
    """

    def __init__(self, gamma, vcenter=0, vmin=None, vmax=None, clip=False):
        super().__init__(vmin, vmax, clip)
        self.gamma = gamma
        self.vcenter = vcenter

    def __call__(self, value, clip=None):
        result, is_scalar = self.process_value(value)
        self.autoscale_None(result)
        vmin, vmax, vcenter, gamma = self.vmin, self.vmax, self.vcenter, self.gamma
        if not vmin <= vcenter <= vmax:
            raise ValueError("vmin, vcenter, vmax must be in ascending order")

        resdat = result.data.astype(float)
        out = np.full_like(resdat, 0.5)
        neg, pos = resdat < vcenter, resdat > vcenter

        if vcenter > vmin:
            d = np.clip((vcenter - resdat[neg]) / (vcenter - vmin), 0, 1)
            out[neg] = 0.5 - 0.5 * np.power(d, gamma)
        if vmax > vcenter:
            d = np.clip((resdat[pos] - vcenter) / (vmax - vcenter), 0, 1)
            out[pos] = 0.5 + 0.5 * np.power(d, gamma)

        result = np.ma.array(out, mask=result.mask, copy=False)
        return result[0] if is_scalar else result

    def inverse(self, value):
        vmin, vmax, vcenter, gamma = self.vmin, self.vmax, self.vcenter, self.gamma
        value = np.asarray(value, dtype=float)
        out = np.full_like(value, vcenter, dtype=float)
        neg, pos = value < 0.5, value > 0.5

        out[neg] = vcenter - np.power((0.5 - value[neg]) / 0.5, 1 / gamma) * (vcenter - vmin)
        out[pos] = vcenter + np.power((value[pos] - 0.5) / 0.5, 1 / gamma) * (vmax - vcenter)
        return out


def _discover_subtype_groups(split_type):
    """
    Maps each general cancer type that has subtype data to its subtype suffixes,
    by matching HIST_SPLIT_DISTANCES_P filenames against the general cancer types
    available in FILTERED_RESULTS_DISTANCES_P.
    e.g. {'brca': ['ductal', 'ductal_her', 'lobular'], 'stad': [...], 'ucec': [...]}
    """
    general_types = {os.path.splitext(f)[0] for f in os.listdir(FILTERED_RESULTS_DISTANCES_P)
                      if f.endswith('.csv')}
    groups = defaultdict(list)
    for f in sorted(os.listdir(pjoin(RESULTS_P, split_type + "_distances"))):
        if not f.endswith('.csv'):
            continue
        stem = os.path.splitext(f)[0]
        matches = [g for g in general_types if stem.startswith(g + '_')]
        if not matches:
            print(f"WARNING: could not match {f} to a general cancer type, skipping.")
            continue
        # longest match avoids e.g. 'coad' shadowing 'coadread'
        general = max(matches, key=len)
        groups[general].append(stem[len(general) + 1:])
    return groups


def _load_distances(path):
    """Reads a distances CSV and strips the whitespace padding these files are written with."""
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    obj_cols = df.select_dtypes(include='object').columns
    df[obj_cols] = df[obj_cols].apply(lambda s: s.str.strip())
    return df


def _significant_pathways(general_df, q_threshold=SIG_Q_THRESHOLD):
    """All significant pathways (q_value < q_threshold) for the general cancer type, ranked by q_value."""
    ranked = general_df.dropna(subset=['q_value']).sort_values('q_value')
    return ranked[ranked['q_value'] < q_threshold]


def _coverage_pct(row):
    num_genes, num_covered = row.get('num_genes'), row.get('num_covered_genes')
    if pd.isna(num_genes) or pd.isna(num_covered) or num_genes == 0:
        return np.nan
    return 100 * num_covered / num_genes


def _build_panel_matrices(general_type, subtypes, split_type):
    """Returns (delta_means matrix, coverage% matrix), rows=top pathways, cols=[general, *subtypes]."""
    general_df = _load_distances(pjoin(FILTERED_RESULTS_DISTANCES_P, f"{general_type}.csv"))
    top_df = _significant_pathways(general_df)

    pathway_ids = top_df['pathway'].tolist()
    row_labels = [
        short_pathway_name(name) for name in top_df['pathway_name'].fillna(top_df['pathway'])
    ]

    col_names = [general_type] + subtypes
    col_dfs = {general_type: general_df}
    for subtype in subtypes:
        col_dfs[subtype] = _load_distances(pjoin(RESULTS_P, split_type + "_distances", f"{general_type}_{subtype}.csv"))

    delta_matrix = pd.DataFrame(index=pathway_ids, columns=col_names, dtype=float)
    cov_matrix = pd.DataFrame(index=pathway_ids, columns=col_names, dtype=float)

    for col in col_names:
        df = col_dfs[col].set_index('pathway')
        for pw in pathway_ids:
            if pw not in df.index:
                continue
            row = df.loc[pw]
            delta_matrix.loc[pw, col] = row.get('delta_means')
            cov_matrix.loc[pw, col] = _coverage_pct(row)

    delta_matrix.index = row_labels
    cov_matrix.index = row_labels
    return delta_matrix, cov_matrix


def plot_subtype_heatmaps(split_type, save_path=None):
    groups = _discover_subtype_groups(split_type)
    if not groups:
        print(f"No cancer types with subtype data found in {split_type.upper()}_DISTANCES_P.")
        return

    general_types = sorted(groups)
    n = len(general_types)
    ncols = min(n, 3)
    nrows = math.ceil(n / ncols)

    # Build all panel matrices up front so every heatmap can share one color scale.
    panel_data = {}
    all_vals = []
    for general_type in general_types:
        subtypes = sorted(groups[general_type])
        delta_matrix, cov_matrix = _build_panel_matrices(general_type, subtypes, split_type)
        panel_data[general_type] = (delta_matrix, cov_matrix)
        all_vals.append(delta_matrix.values[np.isfinite(delta_matrix.values)])

    all_vals = np.concatenate(all_vals) if all_vals else np.array([0.0])
    vmax = np.abs(all_vals).max() if all_vals.size else 1.0
    norm = TwoSlopePowerNorm(gamma=DELTA_MEANS_GAMMA, vmin=-vmax, vcenter=0, vmax=vmax)

    # Panels can have different numbers of significant pathways; size the figure
    # off the tallest panel in each grid row so every panel's cells stay legible.
    max_rows_per_grid_row = [
        max((len(panel_data[general_types[i]][0]) for i in range(r * ncols, min((r + 1) * ncols, n))), default=0)
        for r in range(nrows)
    ]
    fig_height = sum(ROW_HEIGHT_IN * rows + 0.5 for rows in max_rows_per_grid_row)

    fig, axes = plt.subplots(
        nrows, ncols, squeeze=False,
        figsize=(7 * ncols, fig_height),
        gridspec_kw={"wspace": 1.1, "height_ratios": [max(rows, 1) for rows in max_rows_per_grid_row]},
    )

    for i, general_type in enumerate(general_types):
        ax = axes[i // ncols][i % ncols]
        delta_matrix, cov_matrix = panel_data[general_type]
        annot = cov_matrix.applymap(lambda v: f"{v:.0f}%" if pd.notna(v) else "")

        sns.heatmap(
            delta_matrix, ax=ax, cmap=DELTA_MEANS_CMAP, norm=norm,
            annot=annot, fmt="", linewidths=0.5, linecolor="white",
            mask=delta_matrix.isna(), cbar=False,
        )
        ax.set_title(general_type.upper(), fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis='x', rotation=30)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis('off')

    sm = plt.cm.ScalarMappable(norm=norm, cmap=DELTA_MEANS_CMAP)
    fig.colorbar(sm, ax=axes.ravel().tolist(), location="right", label="delta means", shrink=0.6, pad=0.03, fraction=0.03)

    fig.suptitle(
        f"Significant pathway hits (FDR(p-value) < {SIG_Q_THRESHOLD}): general cohort vs. histological subtypes\n"
        "Color = delta means |   Label = coverage %",
        fontsize=13, fontweight="bold", y=1.02,
    )

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {save_path}")
    else:
        plt.show()


if __name__ == "__main__":
    dir = pjoin(FIGURES_P, "figure_05_genes/cancer_subtypes")
    os.makedirs(dir, exist_ok=True)
    plot_subtype_heatmaps("hist_split", save_path=pjoin(dir, "subtype_pathway_heatmaps.png"))
    plot_subtype_heatmaps("genetic_split", save_path=pjoin(dir, "subtype_pathway_heatmaps_genetic.png"))
