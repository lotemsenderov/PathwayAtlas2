# Splits each cancer's distances CSV in RESULTS_DISTANCES_P into two files,
# based on the KEGG id prefix in the 'pathway' column:
#   m_<cancer>.csv    - rows for KEGG modules (id starts with KEGG_MODULE_PREFIX, e.g. M00002)
#   hsa_<cancer>.csv  - rows for KEGG pathways (id starts with KEGG_PATHWAY_PREFIX, e.g. hsa00010)
# Both output files are written back into RESULTS_DISTANCES_P.

import glob
import os
from os.path import join as pjoin

import pandas as pd

from definitions import *

PATHWAY_COL = 'pathway'


def split_distances_csv(csv_path):
    """
    Splits a single cancer distances CSV into module ('m_<cancer>.csv') and
    hsa pathway ('hsa_<cancer>.csv') files, written into the same directory.
    """
    cancer_name = os.path.splitext(os.path.basename(csv_path))[0]
    df = pd.read_csv(csv_path)

    is_module = df[PATHWAY_COL].str.startswith(KEGG_MODULE_PREFIX)
    is_pathway = df[PATHWAY_COL].str.startswith(KEGG_PATHWAY_PREFIX)

    unmatched = df[~(is_module | is_pathway)]
    if len(unmatched):
        print(f"WARNING: {cancer_name}.csv has {len(unmatched)} row(s) with an "
              f"unrecognized pathway id prefix, e.g. {unmatched[PATHWAY_COL].iloc[0]!r}")

    module_dir = pjoin(RESULTS_P, "modules")
    pathway_dir = pjoin(RESULTS_P, "hsas")
    os.makedirs(module_dir, exist_ok=True)
    os.makedirs(pathway_dir, exist_ok=True)
    module_path = pjoin(module_dir, f"m_{cancer_name}.csv")
    pathway_path = pjoin(pathway_dir, f"hsa_{cancer_name}.csv")
    df[is_module].to_csv(module_path, index=False)
    df[is_pathway].to_csv(pathway_path, index=False)
    print(f"{cancer_name}: {is_module.sum()} module rows -> {module_path}, "
          f"{is_pathway.sum()} pathway rows -> {pathway_path}")


def main():
    csv_paths = glob.glob(pjoin(RESULTS_DISTANCES_P, "*.csv"))
    # Skip already-split outputs in case this script is re-run.
    csv_paths = [p for p in csv_paths
                 if not os.path.basename(p).startswith(('m_', 'hsa_'))]

    if not csv_paths:
        print(f"No distances CSV files found in {RESULTS_DISTANCES_P}")
        return

    for csv_path in csv_paths:
        split_distances_csv(csv_path)


if __name__ == '__main__':
    main()
