# Computes, per cancer type, the breakdown of mutation types (Missense_Mutation, Nonsense_Mutation,
# Frame_Shift_Del, Splice_Site, etc.) seen across all of that cancer's TCGA studies.
#
# The mutation CSVs already cached in CBIO_MUTATION_STUDIES only contain missense mutations
# (study_to_csv in cbio_api.py filters every other mutationType out at download time), so this
# script re-queries cBioPortal for full, unfiltered mutation-type counts per study, caches those
# counts separately (CBIO_MUTATION_TYPE_COUNTS_P), and aggregates them by cancer type using
# CANCER_STUDIES_DICT.

import os
import pandas as pd
import matplotlib.pyplot as plt
from os.path import join as pjoin
from cbio_api import CbioApi
from definitions import *


def plot_missense_ratios(ratios_df, save_path, dpi=300):
    """
    Big bar plot of the Missense_Mutation ratio for every cancer type, sorted highest to lowest.
    """
    set_paper_palette()
    sorted_ratios = ratios_df[MISSENSE_MUTATION].sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(max(10, len(sorted_ratios) * 0.35), 6))
    bars = ax.bar(range(len(sorted_ratios)), sorted_ratios.values,
                   width=0.7, color=COLOR_MAP['significant'], alpha=0.85, zorder=3)

    for bar, val in zip(bars, sorted_ratios.values):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.2f}",
                 ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_xticks(range(len(sorted_ratios)))
    ax.set_xticklabels(sorted_ratios.index, rotation=45, ha='right', fontsize=8)
    ax.set_xlim(-0.6, len(sorted_ratios) - 0.4)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Missense mutation ratio\n(missense / all mutations)", fontsize=11)
    ax.set_xlabel("Cancer type", fontsize=11)
    ax.set_title("Missense mutation ratio by cancer type", fontsize=13)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved missense ratio bar plot to {save_path}")

if __name__ == '__main__':
    cbio = CbioApi()

    for institution in INSTITUTIONS:
        print(f"----- Downloading mutation type counts for {institution.upper()} studies -----")
        cbio.download_mutation_type_counts(institution=institution)

    print("----- Aggregating mutation type counts by cancer type -----")

    cancer_type_counts = {}
    for cancer_type, study_ids in CANCER_STUDIES_DICT.items():
        combined = pd.Series(dtype='int64')
        for study_id in study_ids:
            counts_path = pjoin(CBIO_MUTATION_TYPE_COUNTS_P, f"{study_id}.csv")
            if not os.path.exists(counts_path):
                print(f"    WARNING: missing mutation type counts for {study_id}, skipping.")
                continue
            study_counts = pd.read_csv(counts_path, index_col='MutationType')['Count']
            combined = combined.add(study_counts, fill_value=0)
        if combined.empty:
            print(f"    WARNING: no data found for cancer type {cancer_type}, skipping.")
            continue
        cancer_type_counts[cancer_type] = combined

    counts_df = pd.DataFrame(cancer_type_counts).T.fillna(0).astype(int)
    counts_df.index.name = 'cancer_type'
    counts_df['total_mutations'] = counts_df.sum(axis=1)

    ratios_df = counts_df.drop(columns='total_mutations').div(counts_df['total_mutations'], axis=0)
    ratios_df['total_mutations'] = counts_df['total_mutations']

    os.makedirs(MUTATION_TYPE_RATIOS_P, exist_ok=True)
    counts_df.to_csv(pjoin(MUTATION_TYPE_RATIOS_P, 'mutation_type_counts_by_cancer.csv'))
    ratios_df.to_csv(pjoin(MUTATION_TYPE_RATIOS_P, 'mutation_type_ratios_by_cancer.csv'))

    print(f"Saved counts and ratios for {len(counts_df)} cancer types to {MUTATION_TYPE_RATIOS_P}")
    print("\nMissense_Mutation ratio by cancer type (highest first):")
    print(ratios_df[MISSENSE_MUTATION].sort_values(ascending=False).to_string(float_format='%.3f'))

    plot_missense_ratios(ratios_df, pjoin(MUTATION_TYPE_RATIOS_P, 'missense_ratio_by_cancer.png'))
