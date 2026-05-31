# Plot cancer similarity matrix and cancer×pathway heatmap
# directly from per-cancer distance files in RESULTS_DISTANCES_P
# (replaces the old p12_*_cancer_cluster_enrichment_matrix.csv approach)

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from definitions import FILTERED_RESULTS_DISTANCES_P, FIGURES_P, CANCER_SUBTYPES, set_paper_palette
set_paper_palette()

# Do not use adjustText; prefer deterministic radial placement with connector lines
ADJUST_TEXT_AVAILABLE = False

output_folder = os.path.join(FIGURES_P, 'figure_03_validation', 'cancer_clustering')
os.makedirs(output_folder, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def hierarchical_order(df, axis=0, method='ward', metric='euclidean'):
    """Return reordered index/columns using Ward hierarchical clustering."""
    data = df.fillna(0).values if axis == 0 else df.fillna(0).T.values
    if data.shape[0] < 2:
        return df.index if axis == 0 else df.columns
    Z = linkage(data, method=method, metric=metric)
    order = leaves_list(Z)
    return (df.index if axis == 0 else df.columns)[order]


def load_distance_matrix(db_type="pathway"):
    """
    Scan FILTERED_RESULTS_DISTANCES_P for per-cancer CSVs and build a
    (cancers × pathway_ids) DataFrame of delta_means values.

    File naming convention assumed:
        <cancer>_<db_type>_distances.csv   – e.g. brca_pathway_distances.csv
        <cancer>_<db_type>_filtered.csv    – alternative suffix
        <cancer>.csv                        – single-db folder (fallback)

    The id column is the first column (e.g. 'pathway' or 'module').
    The value column used is 'delta_means'.
    The pathway name is taken from 'pathway_name' when available.
    """
    print(f"[DEBUG] Loading distance matrix for db_type='{db_type}'")
    print(f"[DEBUG] Search path: {FILTERED_RESULTS_DISTANCES_P}")
    # Try several glob patterns and collect all candidate files
    patterns = [
        os.path.join(FILTERED_RESULTS_DISTANCES_P, db_type, "*.csv"),          # subfolder per db_type
        os.path.join(FILTERED_RESULTS_DISTANCES_P, f"*_{db_type}*.csv"),        # flat, tagged files
        os.path.join(FILTERED_RESULTS_DISTANCES_P, "*.csv"),                    # flat, single db
    ]

    candidate_files = []
    for pat in patterns:
        found = sorted(glob.glob(pat))
        print(f"[DEBUG] Pattern '{pat}' found {len(found)} files")
        candidate_files.extend(found)

    # remove duplicates while preserving order
    seen = set()
    files = []
    for p in candidate_files:
        if p not in seen:
            seen.add(p)
            files.append(p)

    if not files:
        raise FileNotFoundError(
            f"No CSV files found under {FILTERED_RESULTS_DISTANCES_P}.\nTried patterns:\n  " + "\n  ".join(patterns)
        )

    # We'll process all candidate files but filter rows inside each file
    print(f"[DEBUG] Inspecting {len(files)} candidate files; rows will be filtered by content for db_type='{db_type}'")

    records = {}        # cancer -> Series(index=pathway_id, values=delta_means)
    id_to_name = {}     # pathway_id -> human-readable name (last seen wins)

    print(f"[DEBUG] Processing {len(files)} files...")
    for fpath in files:
        # Derive cancer label from filename
        fname = os.path.splitext(os.path.basename(fpath))[0]
        # Strip known suffixes to get the cancer code
        for suffix in (f"_{db_type}_distances", f"_{db_type}_filtered",
                       f"_{db_type}", "_distances", "_filtered"):
            if fname.endswith(suffix):
                fname = fname[: -len(suffix)]
                break
        cancer = fname
        if cancer.lower() in CANCER_SUBTYPES:
            continue  # skip category files

        df = pd.read_csv(fpath)

        # Identify the pathway/module ID column (first column)
        id_col = df.columns[0]

        if 'delta_means' not in df.columns:
            print(f"  [DEBUG] [skip] {fpath}: no 'delta_means' column")
            continue

        # Filter rows by db_type using ID patterns (modules start with 'M' digits; pathways start with 'hsa')
        ids = df[id_col].astype(str).str.strip().fillna("")
        if db_type == 'module':
            mask = ids.str.match(r'^[Mm]\d+')
        elif db_type == 'pathway':
            mask = ids.str.lower().str.startswith('hsa')
        else:
            mask = pd.Series([True] * len(df), index=df.index)

        n_total = len(df)
        n_matched = int(mask.sum())
        print(f"  [DEBUG] {cancer}: loaded {n_total} rows, {n_matched} match '{db_type}'")

        if n_matched == 0:
            print(f"  [DEBUG] {fpath}: no rows match db_type='{db_type}', skipping file")
            continue

        df = df[mask]
        df = df.dropna(subset=[id_col, 'delta_means'])
        df = df.drop_duplicates(subset=[id_col])
        print(f"  [DEBUG] {cancer}: after cleaning {len(df)} rows")

        # Collect id→name mapping
        if 'pathway_name' in df.columns:
            for _, row in df[[id_col, 'pathway_name']].iterrows():
                id_to_name[row[id_col]] = " - ".join(str(row['pathway_name']).split(" - ")[:-2])

        records[cancer] = df.set_index(id_col)['delta_means']

    if not records:
        raise ValueError(
            f"Loaded {len(files)} file(s) but none contained a 'delta_means' column."
        )

    # Build (cancers × pathways) matrix; missing combinations → NaN
    matrix = pd.DataFrame(records).T          # shape: cancers × pathways
    print(f"[DEBUG] Initial matrix shape: {matrix.shape}")

    min_pathways = 50
    # .count(axis=1) counts non-NaN values for each cancer (row)
    cancers_to_keep = matrix.count(axis=1) >= min_pathways

    original_count = len(matrix)
    matrix = matrix[cancers_to_keep]
    new_count = len(matrix)

    print(f"[DEBUG] Filtering: Kept {new_count}/{original_count} cancers with >= {min_pathways} pathways.")
    print(f"[DEBUG] Final matrix shape: {matrix.shape}")




    matrix.index.name = "cancer"
    matrix.columns.name = id_col if files else "pathway_id"

    print(f"  Matrix shape: {matrix.shape}  ({matrix.shape[0]} cancers, {matrix.shape[1]} pathways/modules)")
    return matrix, id_to_name


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_clusters(db_type="pathway"):
    print(f"\n{'='*60}")
    print(f"Processing Plots for {db_type.upper()} distances...")
    print(f"{'='*60}")

    try:
        delta_filt, id_to_name = load_distance_matrix(db_type)
        print(f"[DEBUG] Successfully loaded distance matrix")
    except (FileNotFoundError, ValueError) as e:
        print(f"[ERROR] {e}")
        return


    # Determine tick colors based on the original ID before renaming
    xtick_colors = {}
    count_052 = 0
    for col_id in delta_filt.columns:
        # Get the final name that will be displayed
        display_name = id_to_name.get(col_id, col_id)

        # Check if the original ID starts with '052'
        if str(col_id).startswith("052"):
            xtick_colors[display_name] = "red"  # Target color
            count_052 += 1
        else:
            xtick_colors[display_name] = "black"  # Default color

    print(f"[DEBUG] Found {count_052} pathways starting with '052'")
    # rename columns to human-readable names
    delta_filt = delta_filt.rename(columns=lambda c: id_to_name.get(c, c))
    print(f"[DEBUG] Renamed columns to human-readable names")

    # If there are too few cancers or pathways, skip plotting to avoid errors
    if delta_filt.shape[0] < 2 or delta_filt.shape[1] < 1:
        print(f"[DEBUG] Insufficient data for plotting: cancers={delta_filt.shape[0]}, pathways={delta_filt.shape[1]}")
        print(f"[DEBUG] Skipping plots for db_type='{db_type}'")
        return


    # -----------------------------------------------------------------------
    # Plot D: PCA of cancers in pathway functional space
    # -----------------------------------------------------------------------
    print(f"  Plotting D: {db_type} PCA...")
    X        = delta_filt.fillna(0)
    X_scaled = StandardScaler().fit_transform(X.values)

    n_components = min(10, X_scaled.shape[0] - 1, X_scaled.shape[1])
    print(f"[DEBUG] PCA: X shape={X.shape}, n_components={n_components}")
    pca    = PCA(n_components=n_components)
    coords = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_ * 100
    print(f"[DEBUG] PCA explained variance (first 3): {var_exp[:3]}")

    prop_cycle = plt.rcParams['axes.prop_cycle']
    colors = prop_cycle.by_key()['color']

    # Build cancer → category reverse mapping from CANCER_SUBTYPES
    cancer_to_category = {}
    for category, members in CANCER_SUBTYPES.items():
        for member in members:
            cancer_to_category[member.lower()] = category

    CATEGORY_COLORS = {
    'gynecological': '#D8B4E2',   # light purple -- UCEC/CESC color in image
    'renal':         '#1A6B8A',   # dark teal -- KIRP/KIRC
    'lung':          '#1B6B8A',   # dark teal-blue -- LUAD/LUSC
    'glioma':        '#9467bd',   # keep purple -- LGG/GBM
    'liver':         '#5BB8C1',   # light teal -- LIHC
    'uterine':       '#D8B4E2',   # light purple -- UCEC
    'colorectal':    '#F4A460',   # sandy orange -- COAD
    'testicular':    '#ADD8E6',   # light blue -- TGCT
    'gastrointestinal': '#8B7BA8', # muted purple -- STAD
    }

    INDIVIDUAL_COLORS = {
        'pan_cancer': '#000000',
        'brca':       '#C8413B',   # salmon-red -- BRCA
        'skcm':       '#A0522D',   # brownish-red -- SKCM
        'hnsc':       '#8FBC45',   # yellow-green -- HNSC
        'blca':       '#F0E68C',   # yellow -- BLCA
        'thca':       '#9B59B6',   # purple -- THCA
    }
    
    # "other" cancers each get a distinct color from the prop_cycle
    other_cancers = [str(c).lower() for c in X.index
                     if str(c).lower() not in cancer_to_category
                     and str(c).lower() not in INDIVIDUAL_COLORS]
    other_colors = {c: colors[i % len(colors)] for i, c in enumerate(other_cancers)}
    def _cancer_color_by_category(cancer_name):
        key = str(cancer_name).lower()
        if key in INDIVIDUAL_COLORS:
            return INDIVIDUAL_COLORS[key], key
        cat = cancer_to_category.get(key)
        if cat is not None:
            return CATEGORY_COLORS.get(cat, '#888888'), cat
        return other_colors.get(key, '#888888'), key  # unique color per "other"

    # --- Plot D-individual: one color per cancer (original style) ---
    plt.figure(figsize=(12, 9))
    n = len(X.index)
    for i, cancer in enumerate(X.index):
        x, y = coords[i, 0], coords[i, 1]
        plt.scatter(x, y, s=400, edgecolors='black',
                    alpha=0.8, color=colors[i % len(colors)])
        label = str(cancer).replace("_", " ")
        angle = i * 360.0 / max(1, n)
        x_offset = 30 * np.cos(np.radians(angle))
        y_offset = 30 * np.sin(np.radians(angle))
        plt.annotate(label, (x, y), fontsize=20,            
                     xytext=(x_offset, y_offset), textcoords='offset points',
                     ha='left', weight='bold',
                     arrowprops=dict(arrowstyle='-', lw=1, alpha=0.6))

    plt.axhline(0, color='grey', lw=1, ls='--')
    plt.axvline(0, color='grey', lw=1, ls='--')
    plt.xlabel(f'PC1 ({var_exp[0]:.1f}%)', fontsize=14)
    plt.ylabel(f'PC2 ({var_exp[1]:.1f}%)', fontsize=14)
    sns.despine()

    out_d = os.path.join(output_folder, f'p12_{db_type}_pca')
    print(f"[DEBUG] Saving PCA plot to: {out_d}.png")
    plt.savefig(f"{out_d}.png", dpi=600, bbox_inches='tight')
    plt.close()

    # --- Plot D-category: colored by CANCER_SUBTYPES category ---
    fig_cat, ax_cat = plt.subplots(figsize=(12, 9))
    for i, cancer in enumerate(X.index):
        x, y = coords[i, 0], coords[i, 1]
        dot_color, _ = _cancer_color_by_category(cancer)
        ax_cat.scatter(x, y, s=400, edgecolors='black',
                       alpha=0.8, color=dot_color, zorder=3)
        label = str(cancer).replace("_", " ")
        angle = i * 360.0 / max(1, n)
        x_offset = 30 * np.cos(np.radians(angle))
        y_offset = 30 * np.sin(np.radians(angle))
        ax_cat.annotate(label, (x, y), fontsize=20,            # the font size of the labels (e.g. label is 'brca' or 'pan_cancer')
                        xytext=(x_offset, y_offset), textcoords='offset points',
                        ha='left', weight='bold',
                        arrowprops=dict(arrowstyle='-', lw=1, alpha=0.6))

    ax_cat.axhline(0, color='grey', lw=1, ls='--')
    ax_cat.axvline(0, color='grey', lw=1, ls='--')
    ax_cat.set_xlabel(f'PC1 ({var_exp[0]:.1f}%)', fontsize=12)
    ax_cat.set_ylabel(f'PC2 ({var_exp[1]:.1f}%)', fontsize=12)
    sns.despine(ax=ax_cat)

    out_d_cat = os.path.join(output_folder, f'p12_{db_type}_pca_by_category')
    print(f"[DEBUG] Saving category-colored PCA plot to: {out_d_cat}.png")
    fig_cat.savefig(f"{out_d_cat}.png", dpi=600, bbox_inches='tight')
    plt.close(fig_cat)

    # Dynamic zoom plots — fresh figure per group so dots/text can be larger
    zoom_groups = [
        CANCER_SUBTYPES['colorectal'], CANCER_SUBTYPES['gastrointestinal'],CANCER_SUBTYPES['lung']
    ]
    cancer_names = [str(c).lower() for c in X.index]
    for zoom_idx, targets in enumerate(zoom_groups, 1):
        # find bounding box of target cancers
        xs, ys = [], []
        for j, name in enumerate(cancer_names):
            if any(t in name or name in t for t in targets):
                xs.append(coords[j, 0])
                ys.append(coords[j, 1])
        if not xs:
            continue
        pad_x = max(1.0, (max(xs) - min(xs)) * 0.4)
        pad_y = max(1.0, (max(ys) - min(ys)) * 0.4)
        xlim = (min(xs) - pad_x, max(xs) + pad_x)
        ylim = (min(ys) - pad_y, max(ys) + pad_y)

        fig_z, ax_z = plt.subplots(figsize=(10, 6))
        for i, cancer in enumerate(X.index):
            cx, cy = coords[i, 0], coords[i, 1]
            if not (xlim[0] <= cx <= xlim[1] and ylim[0] <= cy <= ylim[1]):
                continue
            ax_z.scatter(cx, cy, s=1400, edgecolors='black',
                         alpha=0.85, color=_cancer_color_by_category(cancer)[0], zorder=3)
            label = str(cancer).replace('_', ' ')
            ax_z.annotate(label, (cx, cy), fontsize=22, weight='bold',
                          xytext=(0, 16), textcoords='offset points',
                          ha='center', va='bottom')

        ax_z.axhline(0, color='grey', lw=1, ls='--')
        ax_z.axvline(0, color='grey', lw=1, ls='--')
        ax_z.set_xlim(*xlim)
        ax_z.set_ylim(*ylim)
        ax_z.set_xlabel(f'PC1 ({var_exp[0]:.1f}%)', fontsize=13)
        ax_z.set_ylabel(f'PC2 ({var_exp[1]:.1f}%)', fontsize=13)
        sns.despine(ax=ax_z)
        fig_z.savefig(f"{out_d}_zoom{zoom_idx}.png", dpi=150, bbox_inches='tight')
        plt.close(fig_z)


    # # -----------------------------------------------------------------------
    # # Plot A: Clustered Heatmap (cancers = rows, pathways = columns)
    # # -----------------------------------------------------------------------
    # print(f"  Plotting A: {db_type} Heatmap (cancers × pathways)...")
    # row_order = hierarchical_order(delta_filt, axis=0)   # cancers
    # col_order = hierarchical_order(delta_filt, axis=1)   # pathways/modules

    # delta_ordered = delta_filt.loc[row_order, col_order].fillna(0)

    # vmax = np.nanpercentile(np.abs(delta_filt.values), 98)
    # vmin = -vmax

    # fig_width  = max(20, delta_ordered.shape[1] * 0.07)
    # fig_height = max(8,  delta_ordered.shape[0] * 0.35)

    # fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    # im = ax.imshow(delta_ordered.values, aspect='auto', cmap='RdBu_r',
    #                vmin=vmin, vmax=vmax, interpolation='nearest')

    # ax.set_yticks(range(delta_ordered.shape[0]))
    # ax.set_yticklabels(delta_ordered.index, fontsize=9)

    # ax.set_xticks(range(delta_ordered.shape[1]))
    # ax.set_xticklabels(delta_ordered.columns, rotation=90, fontsize=5)

    # # --- NEW: Color the specific tick labels ---
    # for tick_label in ax.get_xticklabels():
    #     label_text = tick_label.get_text()
    #     color = xtick_colors.get(label_text, "black")
    #     tick_label.set_color(color)

    #     # Optional: Make the red labels bold so they are easier to read at fontsize=5
    #     if color == "red":
    #         tick_label.set_fontweight("bold")
    # # -------------------------------------------

    # plt.colorbar(im, ax=ax, fraction=0.02, pad=0.01, label='Delta Means')
    # ax.set_title(
    #     f'{db_type.upper()} Enrichment: Delta Means\n'
    #     f'({delta_ordered.shape[1]} pathways, {delta_ordered.shape[0]} cancers)',
    #     fontsize=14)

    # plt.tight_layout()
    # out_a = os.path.join(output_folder, f'p12_{db_type}_heatmap.png')
    # print(f"[DEBUG] Saving heatmap plot to: {out_a}")
    # plt.savefig(out_a, dpi=150, bbox_inches='tight')
    # plt.close()
    # print(f"[DEBUG] Saved: {out_a}")

    # -----------------------------------------------------------------------
    # Plot B: Cancer–Cancer Cosine Similarity + Left Dendrogram
    # -----------------------------------------------------------------------
    print(f"  Plotting B: {db_type} Cancer Similarity + Dendrogram...")
    delta_filled = delta_filt.fillna(0)

    denom  = np.linalg.norm(delta_filled.values, axis=1, keepdims=True) + 1e-12
    normed = delta_filled.values / denom
    sim_mat = pd.DataFrame(normed @ normed.T,
                           index=delta_filled.index,
                           columns=delta_filled.index)

    Z     = linkage(sim_mat, method='ward', metric='euclidean')
    order = leaves_list(Z)
    sim_ordered = sim_mat.iloc[order, order]

    fig, (ax_dendro, ax_matrix) = plt.subplots(
        1, 2, figsize=(12, 10),
        gridspec_kw={'width_ratios': [0.15, 1], 'wspace': 0.2}
    )

    with plt.rc_context({'lines.linewidth': 1.5}):
        dendrogram(Z, orientation='left', ax=ax_dendro,
                   color_threshold=0, above_threshold_color='black',
                   no_labels=True)
    ax_dendro.set_axis_off()

    im = ax_matrix.imshow(sim_ordered.values, aspect='auto',
                          cmap='RdBu_r', vmin=-1, vmax=1)

    ax_matrix.set_yticks(range(len(sim_ordered)))
    ax_matrix.set_yticklabels(sim_ordered.index, fontsize=9)
    ax_matrix.set_xticks(range(len(sim_ordered)))
    ax_matrix.set_xticklabels(sim_ordered.columns, rotation=90, fontsize=9)

    plt.colorbar(im, ax=ax_matrix, fraction=0.046, pad=0.04,
                 label='Cosine Similarity')
    ax_matrix.set_title(f'Cancer Similarity: {db_type.upper()}', fontsize=14, pad=20)

    out_b = os.path.join(output_folder, f'p12_{db_type}_cancer_similarity.png')
    print(f"[DEBUG] Saving cancer similarity plot to: {out_b}")
    plt.savefig(out_b, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"[DEBUG] Saved: {out_b}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"\n[DEBUG] Starting plot generation...")
    print(f"[DEBUG] Output folder: {output_folder}")
    for db in ["pathway", "module"]:
        plot_clusters(db)
    print(f"\n{'='*60}")
    print(f"Done. All p12 plots saved to: {output_folder}")
    print(f"{'='*60}")