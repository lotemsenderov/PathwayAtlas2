# Here we want for each cancer-results-file to write for each of the pathways some
# statistics about the amount of data we used to get the result
# 1. Number of mutations (rows of the pathway in the cancer SNVs files)
# 2. Total length of the genes in the pathway
# 3. Number of genes in the pathway
# 4. "Covered" genes:
#       Number of genes in the pathway that has record (in cancer SNVs files) of 10 or more mutations
#       or at least 1 mutation per 100 bp (COVERAGE_PERCENTAGE_THRESHOLD)
# 5. pathway name (metadata)

# Read data from RESULTS_DISTANCES_P folder (for cancer name and pathway ID),
# KEGG_PATHWAY_METADATA_FILE (for pathway's genes and metadata ["name"],
# KeggGenes objects for "is CDS" and aa_seq and more,
# and CBIO_CANCER_MUTATIONS for the mutations record

# Write data back to RESULTS_DISTANCES_P new columns

# Filter out pathways that has coverage precentage lower that PATHWAY_COVERAGE_THRESHOLD


import os
import pickle
import pandas as pd
from tqdm import tqdm
from definitions import *


def get_gene_info_cache():
    """
    Scans the KEGG_GENES_P directory once to cache AA lengths.
    Robustly handles cases where the pickle contains a dict or an object.
    """
    cache = {}
    pickle_files = [f for f in os.listdir(KEGG_GENES_P) if f.endswith('.pickle')]

    for f in tqdm(pickle_files, desc="Caching gene lengths"):
        path = os.path.join(KEGG_GENES_P, f)
        try:
            with open(path, 'rb') as pf:
                data = pickle.load(pf)

                # 1. Extract values based on whether data is a dict or a class instance
                if isinstance(data, dict):
                    k_id = data.get('kegg_id')
                    aa_seq = data.get('aa_seq')
                else:
                    k_id = getattr(data, 'kegg_id', None)
                    aa_seq = getattr(data, 'aa_seq', None)

                # 2. Add to cache if KeggId was found
                if k_id:
                    # Calculate length of sequence if it exists
                    aa_len = len(aa_seq) if aa_seq else 0
                    cache[k_id] = aa_len

        except Exception as e:
            # Silence errors for corrupted files, but you can print for debugging
            continue

    print(f"Cache built with {len(cache)} genes.")
    return cache


def run_coverage_calculation(distances_dir: str, mutations_dir: str, filter: bool = False):
    # 1. Load Pathway Metadata (Names and Gene Lists)
    if not os.path.exists(KEGG_PATHWAY_METADATA_FILE):
        print(f"Error: Metadata not found at {KEGG_PATHWAY_METADATA_FILE}")
        return

    with open(KEGG_PATHWAY_METADATA_FILE, 'rb') as f:
        pathway_metadata = pickle.load(f)

    # 2. Cache Gene Lengths
    gene_lengths = get_gene_info_cache()

    # 3. Iterate through result files
    result_files = [f for f in os.listdir(distances_dir) if f.endswith('.csv')]

    if not result_files:
        print(f"No result files found in {distances_dir}")
        return

    for res_file in result_files:
        print(f"            Updating {res_file}...")
        res_path = os.path.join(distances_dir, res_file)

        # Load the results dataframe
        results_df = pd.read_csv(res_path)
        if results_df.empty:
            print(f"No results found for {res_file}")
            continue

        # Attempt to find the pathway ID column
        # Results usually have a column named 'pathway_id' or the first column is the ID
        pw_col = 'pathway_id' if 'pathway_id' in results_df.columns else results_df.columns[0]

        # 4. Load corresponding cancer mutations
        cancer_mut_path = os.path.join(mutations_dir, res_file)
        if not os.path.exists(cancer_mut_path):
            print(f"Warning: Mutation file not found for {res_file}, skipping.")
            continue

        # Optimized Loading: Single KeggId per row
        mut_df = pd.read_csv(cancer_mut_path, usecols=['KeggId'])
        gene_mutation_counts = mut_df['KeggId'].value_counts().to_dict()

        # 5. Calculate Metrics
        coverage_rows = []

        for _, row in tqdm(results_df.iterrows(), total=len(results_df), desc=f"Calculating coverage for {res_file}"):
            pw_id = row[pw_col]

            if pw_id not in pathway_metadata:
                coverage_rows.append([0, 0, 0, 0, "Unknown"])
                continue

            pw_info = pathway_metadata[pw_id]
            pw_genes = pw_info['genes_ids']
            pw_name = pw_info.get('name', '')

            total_mutations = 0
            total_aa_length = 0
            num_genes = len(pw_genes)
            num_covered_genes = 0

            for g_id in pw_genes:
                # Mutation count for this gene in this cancer
                m_count = gene_mutation_counts.get(g_id, 0)
                total_mutations += m_count

                # AA length from cache
                g_len = gene_lengths.get(g_id, 0)
                total_aa_length += g_len
                
                # Coverage Rule: 10+ mutations OR density >= 1% (COVERAGE_PERCENTAGE_THRESHOLD)
                covered = False
                if m_count >= ABSOLUTE_COUNT_THRESHOLD:
                    covered = True
                elif g_len > 0:
                    # (mutations / length) * 100
                    if (m_count / g_len) * 100 >= COVERAGE_PERCENTAGE_THRESHOLD:
                        covered = True

                if covered:
                    num_covered_genes += 1

            coverage_rows.append([
                total_mutations,
                total_aa_length,
                num_genes,
                num_covered_genes,
                pw_name
            ])

        # 6. Merge and Update
        cols = ['num_mutations', 'total_aa_length', 'num_genes', 'num_covered_genes', 'pathway_name']
        stats_df = pd.DataFrame(coverage_rows, columns=cols)

        # Remove existing versions of these columns so they are "fresh"
        results_df = results_df.drop(columns=cols, errors='ignore')

        for col in cols:
            results_df[col] = stats_df[col]

        if filter:
            # Create a clearly named sub-folder for the backups
            backup_folder = os.path.join(RESULTS_P, "hist_split_distances_unfiltered")    # TODO: move this folder name to the definitions.py
            os.makedirs(backup_folder, exist_ok=True)
            
            backup_path = os.path.join(backup_folder, res_file)
            results_df.to_csv(backup_path, index=False)
            print(f"            Saved unfiltered backup to: {backup_folder}/{res_file}")
        
            # 7. Filter the pathways
            # Calculate the pathway-level coverage percentage: (covered_genes / total_genes) * 100
            # We replace 0 with pd.NA temporarily to avoid division by zero errors, then fill with 0
            pathway_coverage_pct = (results_df['num_covered_genes'] / results_df['num_genes'].replace(0, pd.NA)) * 100
            pathway_coverage_pct = pathway_coverage_pct.fillna(0)
            
            # Filter based on the threshold (Assuming PATHWAY_COVERAGE_THRESHOLD is in your definitions.py)
            filtered_df = results_df[pathway_coverage_pct >= PATHWAY_COVERAGE_THRESHOLD]

            # Override the original file with the filtered dataframe
            filtered_df.to_csv(res_path, index=False)
            
            dropped_count = len(results_df) - len(filtered_df)
            print(f"            Successfully updated and filtered {res_file} (Dropped {dropped_count} pathways)")
        else:
            # Save the updated results without filtering
            results_df.to_csv(res_path, index=False)
            print(f"            Successfully updated {res_file} without filtering.")

if __name__ == "__main__":
    # run_coverage_calculation(RESULTS_DISTANCES_P, CBIO_CANCER_MUTATIONS_P)
    run_coverage_calculation(pjoin(RESULTS_P, 'hist_split_distances'), pjoin(CBIO_P, 'hist_split_mutations'), filter=False)
    run_coverage_calculation(pjoin(RESULTS_P, 'genetic_split_distances'), pjoin(CBIO_P, 'genetic_split_mutations'), filter=False)
    print("\n\nFinished.")