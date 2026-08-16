import os
import sys
import glob
import pandas as pd
from definitions import *
from os.path import join as pjoin
from p7_bootstrap_pathways import bootstrap_pathway_for_cancer

HIST_SUBTYPES_FILE = "subtypes.csv"
CANCER_STUDIES = {"stad": ["stad_tcga_pan_can_atlas_2018.csv"],
                    "ucec": ["ucec_tcga_pan_can_atlas_2018.csv", "ucec_tcga_pub.csv"],
                    "brca": ["brca_tcga_pan_can_atlas_2018.csv"]}

def create_split_csvs(split_type: str, output_paths: dict = None):
    # load the 'split_type' splits csv
    subtypes_csv = pjoin(HIST_SPLIT_P, f"{split_type}.csv")
    subtypes_df = pd.read_csv(subtypes_csv)

    # for each type of "hist_split", get all mutations from patients categorized with the corresponding "SUBTYPE"s
    os.makedirs(pjoin(CBIO_P, f'{split_type}_mutations'), exist_ok=True)

    # for each cancer type and hist_split, create a separate mutation file
    for cancer_type in subtypes_df['cancer_type'].unique():
        print(f"Processing {cancer_type}...")

        cancer_subtypes_df = subtypes_df[subtypes_df['cancer_type'] == cancer_type]
        split_types = cancer_subtypes_df[split_type].unique()

        output_paths = {split: pjoin(CBIO_P, f'{split_type}_mutations', f"{cancer_type}_{split}.csv")
                         for split in split_types}
        
        pending_splits = [s for s in split_types if not os.path.exists(output_paths[s])]
        for split in split_types:
            if split not in pending_splits:
                print(f"  Skipping {cancer_type}/{split}: {output_paths[split]} already exists")
        if not pending_splits:
            continue

        # get cancer type mutations csv
        mutations_file = pjoin(CBIO_CANCER_MUTATIONS_P, f"{cancer_type}.csv")
        mutations_df = pd.read_csv(mutations_file)

        clinical_col_name = 'CANCER_TYPE_DETAILED' if split_type == 'hist_split' else 'SUBTYPE'

        clinical_df = _load_clinical_df_with_subtype(cancer_type, set(cancer_subtypes_df[clinical_col_name].dropna()), split_type)

        for split in pending_splits:
            print(f"    Processing {cancer_type}/{split}...")
            split_rows = cancer_subtypes_df[cancer_subtypes_df[split_type] == split]
            subtypes = split_rows[clinical_col_name].dropna()

            if subtypes.empty:
                print(f"  Skipping {cancer_type}/{split}: no {clinical_col_name} values to match")
                continue

            for type in subtypes:
                if not (clinical_df[clinical_col_name] == type).any():
                    print(f"  Warning: no patients found with {clinical_col_name} == '{type}' "
                          f"({cancer_type}/{split})")

            if not subtypes.empty:
                candidates = clinical_df[clinical_df[clinical_col_name].isin(subtypes)]
            else:
                candidates = clinical_df


            split_mutations_df = mutations_df[mutations_df['PatientId'].isin(candidates['patientId'].unique())]
            split_mutations_df = split_mutations_df.merge(
                candidates[['patientId', clinical_col_name]].drop_duplicates('patientId'),
                left_on='PatientId', right_on='patientId', how='left',
            ).drop(columns='patientId')

            output_path = output_paths[split]
            split_mutations_df.to_csv(output_path, index=False)
            print(f"    Saved {len(split_mutations_df)} mutations for {cancer_type}/{split} "
                  f"({len(candidates)} patients) -> {output_path}")
        
def _load_clinical_df_with_subtype(cancer_type, valid_subtypes, split_type):
    """Build clinical_df (patientId, CANCER_TYPE_DETAILED, SUBTYPE) for a cancer type.
    """
    subtype_dfs = []

    # if the split_type is 'hist_split', we use the CANCER_TYPE_DETAILED column in the sample_*.csv files
    # if the split_type is 'subtype', we want to use the SUBTYPE column in the patient_*.csv files
    clinical_study_type = 'sample' if split_type == 'hist_split' else 'patient'
    clinical_col_name = 'CANCER_TYPE_DETAILED' if split_type == 'hist_split' else 'SUBTYPE'
    
    for study in CANCER_STUDIES[cancer_type]:

        patient_csv = pjoin(CBIO_PATIENT_CLINICAL_STUDIES_P, f"{clinical_study_type}_{study}")
        patient_df = pd.read_csv(patient_csv)

        if clinical_col_name in patient_df.columns and set(patient_df[clinical_col_name].dropna()) & valid_subtypes:
            subtype_dfs.append(patient_df[['patientId', clinical_col_name]].dropna())

    subtype_df = (pd.concat(subtype_dfs, ignore_index=True).drop_duplicates('patientId')
                  if subtype_dfs else pd.DataFrame(columns=['patientId', clinical_col_name]))

    return subtype_df


if __name__ == "__main__":
    # create_subtype_files
    print("Creating split CSVs for hist_split...")
    
    # create_split_csvs('hist_split', output_paths)
    # print("Creating split CSVs for genetic_split...")
    # create_split_csvs('genetic_split', output_paths)

    args = sys.argv[1:]
    if len(args) < 1:
        print("Usage: python -u p7_bootstrap_pathways.py '$SLURM_ARRAY_TASK_ID'")
        sys.exit(1)

    index = int(args[0])

    all_pathway_files = glob.glob(pjoin(KEGG_PATHWAY_SCORES_P, f"*.csv"))
    print(f"Found {len(all_pathway_files)} pathway score files in {KEGG_PATHWAY_SCORES_P}")
    all_cancer_files = glob.glob(pjoin(pjoin(CBIO_P, 'hist_split_mutations'), f"*.csv")) + glob.glob(pjoin(pjoin(CBIO_P, 'genetic_split_mutations'), f"*.csv"))
    print(f"Found {len(all_cancer_files)} cancer mutation files in {pjoin(CBIO_P, 'hist_split_mutations')} and {pjoin(CBIO_P, 'genetic_split_mutations')}")
    # Calculate pathway and cancer indices
    num_cancer_types = len(all_cancer_files)
    pathway_index = index // num_cancer_types
    cancer_index = index % num_cancer_types

    # Check index bounds
    if pathway_index >= len(all_pathway_files) or cancer_index >= len(all_cancer_files):
        print(f"Index {index} is out of range. There are only {len(all_pathway_files)} pathway files and {len(all_cancer_files)} cancer types.")
        sys.exit(1)

    # Get the specific files
    pathway_scores_file = sorted(all_pathway_files)[pathway_index]
    cancer_scores_file = sorted(all_cancer_files)[cancer_index]

    cancer_distances_path = pjoin(RESULTS_P, os.path.join(os.path.basename(os.path.dirname(cancer_scores_file)).replace('mutations', 'distances'), os.path.basename(cancer_scores_file)))
    pathway_name = os.path.splitext(os.path.basename(pathway_scores_file))[0]

    if not os.path.exists(cancer_distances_path):
        print(f"Distances file does not exist: {cancer_distances_path}")
    else:
        cancer_distances_df = pd.read_csv(cancer_distances_path)
        if cancer_distances_df.loc[cancer_distances_df['pathway'] == pathway_name, 'p_value'].notna().any():
            print(f"Bootstrapping already completed for {os.path.basename(cancer_scores_file)} and pathway {pathway_name}")
        else:
            print(f"Bootstrapping pathway {pathway_name} for cancer file {os.path.basename(cancer_scores_file)}...")
            bootstrap_pathway_for_cancer(pathway_scores_file, cancer_scores_file, cancer_distances_path)
            