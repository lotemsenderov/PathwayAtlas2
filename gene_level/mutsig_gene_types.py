"""MutSig driver membership from Supplementary Table 2."""

from pathlib import Path

import pandas as pd

MUTSIG_LIST = Path(__file__).resolve().parents[1] / "data" / "known_associations" / "mutsig_supp_2.xlsx"


def load_driver_symbols(workbook):
    """Read the union of Cancer5000 and Cancer5000-S from the MutSig workbook."""
    membership_columns = ["Cancer5000 (254)", "Cancer5000-S (219)"]
    entries = pd.read_excel(
        workbook,
        sheet_name="Individual q-values",
        header=1,
        usecols=["gene", *membership_columns],
        dtype={"gene": "string"},
    )
    included = entries[membership_columns].eq(1).any(axis=1)
    return entries.loc[included, "gene"].dropna().str.strip().str.upper()


def match_mutsig_drivers(gene_names, workbook=MUTSIG_LIST):
    """Match gene symbols after normalizing case and surrounding whitespace."""
    driver_symbols = load_driver_symbols(workbook)
    return gene_names.astype("string").str.strip().str.upper().isin(driver_symbols)
