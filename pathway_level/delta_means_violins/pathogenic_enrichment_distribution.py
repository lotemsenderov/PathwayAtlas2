from pathlib import Path
import sys
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from definitions import RESULTS_DISTANCES_P, FIGURES_P, COLOR_MAP, set_paper_palette

set_paper_palette()

def plot_pathogenic_enrichment():
    print("Collecting files...")
    all_files = glob.glob(os.path.join(RESULTS_DISTANCES_P, "*.csv"))
    df_list = []

    for f in all_files:
        try:
            # Use on_bad_lines to skip rows with unexpected formatting/commas
            df = pd.read_csv(f, on_bad_lines='skip', engine='c')
            if df.empty or 'delta_means' not in df.columns:
                continue
            df_list.append(df)
        except Exception as e:
            print(f"Warning: Could not parse {os.path.basename(f)}: {e}")
            continue

    if not df_list:
        print("Error: No valid data found.")
        return

    # Combine all distance dataframes
    summary_df = pd.concat(df_list, ignore_index=True)

    
    # filter delta means not in (-0.15, 0.225)
    summary_df = summary_df[(summary_df['delta_means'] >= -0.15) & (summary_df['delta_means'] <= 0.225)]

    # 1. Prepare the Data
    q_threshold = 0.05
    min_q = summary_df[summary_df['q_value'] > 0]['q_value'].min()
    summary_df['q_value_safe'] = summary_df['q_value'].replace(0, min_q / 10)
    summary_df['neg_log_q'] = -np.log10(summary_df['q_value_safe'])

    def categorize(row):
        if row['q_value'] < q_threshold:
            return 'Pathogenic (Sig)' if row['delta_means'] > 0 else 'Benign (Sig)'
        else:
            return 'Not Significant'

    summary_df['Significance'] = summary_df.apply(categorize, axis=1)
    # Create binary significance column used for plotting
    summary_df['Is_Significant'] = summary_df['Significance'].apply(
        lambda x: 'Not Significant' if x == 'Not Significant' else 'Significant'
    )

    # Import plotting helpers
    import matplotlib.transforms as mtransforms
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch

    # Print basic counts
    n_total = len(summary_df)
    n_path_sig = int((summary_df['Significance'] == 'Pathogenic (Sig)').sum())
    n_ben_sig = int((summary_df['Significance'] == 'Benign (Sig)').sum())
    n_not_sig = int((summary_df['Significance'] == 'Not Significant').sum())
    print(f"[INFO] Rows={n_total}, Pathogenic={n_path_sig}, Benign={n_ben_sig}, NotSig={n_not_sig}")

    # 3. Generate the Plot using a helper that supports horizontal and vertical versions
    def _draw_split_violin(ax: plt.Axes, orient: str = 'h') -> None:
        """Draw the split violin with clipping. orient='h' or 'v'."""
        is_horizontal = orient == 'h'
        orient_flag = 'h' if is_horizontal else 'v'

        # Bottom layer: benign (for left/bottom side) + grey
        sns.violinplot(
            data=summary_df,
            x='delta_means' if is_horizontal else None,
            y=None if is_horizontal else 'delta_means',
            hue='Is_Significant',
            split=True,
            orient=orient_flag,
            inner='quartile',
            palette={'Significant': COLOR_MAP['benign'], 'Not Significant': COLOR_MAP['grey']},
            hue_order=['Significant', 'Not Significant'],
            ax=ax,
            cut=0,
        )

        # Top layer: pathogenic (for right/top side) + grey
        sns.violinplot(
            data=summary_df,
            x='delta_means' if is_horizontal else None,
            y=None if is_horizontal else 'delta_means',
            hue='Is_Significant',
            split=True,
            orient=orient_flag,
            inner=None,
            palette={'Significant': COLOR_MAP['pathogenic'], 'Not Significant': COLOR_MAP['grey']},
            hue_order=['Significant', 'Not Significant'],
            ax=ax,
            cut=0,
        )

        # Collect violin polygons robustly
        polys = [c for c in ax.collections if isinstance(c, PolyCollection)]
        if len(polys) == 0:
            print(f"[WARN] No PolyCollection objects found on axis")

        # Convert hex color to RGB tuple in 0-1 range
        from matplotlib.colors import to_rgb
        pathogenic_rgb = np.array(to_rgb(COLOR_MAP['pathogenic']))
        benign_rgb = np.array(to_rgb(COLOR_MAP['benign']))
        grey_rgb = np.array(to_rgb(COLOR_MAP['grey']))

        mapped = []
        for poly in polys:
            try:
                rgba = poly.get_facecolor()[0]
                rgb = np.array(rgba[:3])
            except Exception:
                rgb = np.array([0.0, 0.0, 0.0])

            # assign category by nearest color
            dists = {
                'pathogenic': np.linalg.norm(rgb - pathogenic_rgb),
                'benign': np.linalg.norm(rgb - benign_rgb),
                'grey': np.linalg.norm(rgb - grey_rgb),
            }
            category = min(dists, key=dists.get)

            # compute centroid of polygon vertices (approx) to know side
            centroid_x = None
            centroid_y = None
            try:
                paths = poly.get_paths()
                if paths:
                    verts = paths[0].vertices
                    centroid_x = verts[:, 0].mean()
                    centroid_y = verts[:, 1].mean()
            except Exception:
                centroid_x = None
                centroid_y = None

            mapped.append((poly, category, centroid_x, centroid_y))

        # Style and clip based on category and centroid
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        if is_horizontal:
            clip_right = mtransforms.Bbox.from_extents(0, ymin, xmax, ymax)
            clip_right_trans = mtransforms.TransformedBbox(clip_right, ax.transData)
            clip_left = mtransforms.Bbox.from_extents(xmin, ymin, 0, ymax)
            clip_left_trans = mtransforms.TransformedBbox(clip_left, ax.transData)

            # Style all polygons and clip according to centroid x
            for poly, category, cx, cy in mapped:
                try:
                    rgba = poly.get_facecolor()[0]
                    r, g, b = rgba[:3]
                    poly.set_facecolor((r, g, b, 0.65))
                    poly.set_edgecolor((r, g, b, 1.0))
                    poly.set_linewidth(1.5)
                except Exception:
                    pass

                # Clip only pathogenic/benign halves; leave grey un-clipped so both sides appear
                if category == 'pathogenic':
                    poly.set_clip_box(clip_right_trans)
                elif category == 'benign':
                    poly.set_clip_box(clip_left_trans)

            ax.set_xlim(-0.15, 0.225)
            ax.axhline(0, color='white', linewidth=4, zorder=5)
            ax.axvline(0, color='black', linestyle='--', linewidth=1, alpha=0.5, zorder=1)
            ax.set_xlabel(r'$\Delta\mu$', fontsize=15)
            ax.set_ylabel('')
        else:
            # vertical: split along y=0
            clip_top = mtransforms.Bbox.from_extents(xmin, 0, xmax, ymax)
            clip_top_trans = mtransforms.TransformedBbox(clip_top, ax.transData)
            clip_bottom = mtransforms.Bbox.from_extents(xmin, ymin, xmax, 0)
            clip_bottom_trans = mtransforms.TransformedBbox(clip_bottom, ax.transData)


            # Style and clip based on centroid y for vertical orientation
            for poly, category, cx, cy in mapped:
                try:
                    rgba = poly.get_facecolor()[0]
                    r, g, b = rgba[:3]
                    poly.set_facecolor((r, g, b, 0.65))
                    poly.set_edgecolor((r, g, b, 1.0))
                    poly.set_linewidth(1.5)
                except Exception:
                    pass

                # Clip only pathogenic/benign halves for vertical; leave grey un-clipped
                if category == 'pathogenic':
                    poly.set_clip_box(clip_top_trans)
                elif category == 'benign':
                    poly.set_clip_box(clip_bottom_trans)

            ax.set_ylim(-0.15, 0.225)
            ax.axvline(0, color='white', linewidth=4, zorder=5)
            ax.axhline(0, color='black', linestyle='--', linewidth=1, alpha=0.5, zorder=1)
            ax.set_ylabel(r'$\Delta\mu$', fontsize=15)
            ax.set_xlabel('')

        # Build legend
        n_not_sig = len(summary_df[summary_df['Significance'] == 'Not Significant'])
        n_path_sig = len(summary_df[summary_df['Significance'] == 'Pathogenic (Sig)'])
        n_ben_sig = len(summary_df[summary_df['Significance'] == 'Benign (Sig)'])

        legend_elements = [
            Patch(facecolor=COLOR_MAP['pathogenic'], label=f'Pathogenic (Sig), N={n_path_sig}'),
            Patch(facecolor=COLOR_MAP['benign'], label=f'Benign (Sig), N={n_ben_sig}'),
            Patch(facecolor=COLOR_MAP['grey'], label=f'Not Significant, N={n_not_sig}')
        ]

        # Place legend below the axes, centered (works for both orientations)
        ax.legend(
            handles=legend_elements,
            loc='upper center',
            bbox_to_anchor=(0.5, -0.14),
            fontsize=12,
            frameon=True,
            fancybox=True,
        )

        sns.despine(left=True)

    # Draw horizontal version (original)
    fig, ax = plt.subplots(figsize=(10, 5))
    _draw_split_violin(ax, orient='h')
    plt.tight_layout()
    output_dir = os.path.join(FIGURES_P, "figure_01_overview", "main_results")
    os.makedirs(output_dir, exist_ok=True)
    out_h = os.path.join(output_dir, 'delta_means_split_violin.png')
    try:
        fig.savefig(out_h, bbox_inches='tight', dpi=600)
        fig.savefig(Path(out_h).with_suffix(".pdf"), bbox_inches='tight', dpi=600)
        print(f"[INFO] Saved horizontal violin: {out_h}")
    except Exception as e:
        print(f"[WARN] Could not save horizontal plot: {e}")
    plt.close(fig)

    # Draw vertical version (new)
    fig2, ax2 = plt.subplots(figsize=(4.2, 7.5))
    _draw_split_violin(ax2, orient='v')
    plt.tight_layout()
    out_v = os.path.join(output_dir, 'delta_means_split_violin_vertical.png')
    try:
        fig2.savefig(out_v, bbox_inches='tight', dpi=600)
        fig2.savefig(Path(out_v).with_suffix(".pdf"), bbox_inches='tight', dpi=600)
        print(f"[INFO] Saved vertical violin: {out_v}")
    except Exception as e:
        print(f"[WARN] Could not save vertical plot: {e}")
    plt.close(fig2)


if __name__ == "__main__":
    plot_pathogenic_enrichment()