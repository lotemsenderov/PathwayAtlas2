"""Preprocess the MC3 MAF into per-cancer CSVs for dNdScv input.

dNdScv needs both missense and synonymous coding SNVs (synonymous mutations
calibrate the neutral background rate). We therefore keep variant
classifications {Missense_Mutation, Silent} and SNVs only, and emit the five
columns dNdScv annotates from: sampleID, chr, pos, ref, mut.

Cancer-type naming
------------------
The MC3 clinical files use TCGA acronyms (LUAD, LAML, OV, ...). PathwayAtlas
result files use project names (luad, aml, hgsoc, ...). We translate via
``s2_cancer_to_mine`` so that the per-cancer files (and downstream dNdScv
outputs) line up 1:1 with results/filtered_distances/{name}.csv. Acronyms with
no mapping fall back to their lowercase form. COAD and READ are additionally
pooled into ``coadread`` to match PathwayAtlas.

Output: data/tcga_include_synonyms/per_cancer/{name}.csv  (+ pan_cancer.csv)
        columns: sampleID, chr, pos, ref, mut, gene
"""
from pathlib import Path
import sys
import glob

import pandas as pd

PROJECT_ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "figures" / "figure_03_validation" / "consensus"))

from mappings import s2_cancer_to_mine
MC3 = PROJECT_ROOT / "data" / "tcga_include_synonyms" / "mc3.v0.2.8.PUBLIC.maf.gz"
OUT_DIR = PROJECT_ROOT / "data" / "tcga_include_synonyms" / "per_cancer"
CLIN_GLOB = PROJECT_ROOT / "data" / "cbio_raw" / "patients_clinical_data" / "*pan_can_atlas_2018.csv"

KEEP_VARIANTS = {"Missense_Mutation", "Silent"}
USE_COLS = [
    "Hugo_Symbol", "Chromosome", "Start_Position",
    "Reference_Allele", "Tumor_Seq_Allele2",
    "Variant_Classification", "Variant_Type", "Tumor_Sample_Barcode",
]


def build_patient_to_cancer() -> dict[str, str]:
    """{patient_id (TCGA-XX-XXXX): TCGA acronym} from the clinical tables."""
    mapping: dict[str, str] = {}
    for f in glob.glob(str(CLIN_GLOB)):
        try:
            df = pd.read_csv(f, usecols=["PatientId", "CANCER_TYPE_ACRONYM"])
        except Exception:
            continue
        for pid, ca in zip(df["PatientId"], df["CANCER_TYPE_ACRONYM"]):
            if isinstance(pid, str) and isinstance(ca, str):
                mapping[pid] = ca
    return mapping


def acronym_to_name(acronym: str) -> str | None:
    """TCGA acronym -> PathwayAtlas file name (lowercase fallback, None to skip)."""
    if acronym in s2_cancer_to_mine:
        acr = s2_cancer_to_mine[acronym]        # may be None (e.g. PCPG)
        if acr is not None:
            return acr.lower()
        return None  
    return acronym.lower()


def main():
    if not MC3.exists():
        print(f"MC3 MAF not found at {MC3}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clean rebuild — remove any stale per-cancer files (fixes case-collision dups)
    for old in OUT_DIR.glob("*.csv"):
        old.unlink()

    patient_map = build_patient_to_cancer()
    print(f"Loaded {len(patient_map)} patient->cancer mappings")

    print("Reading MC3 MAF (gzip)…")
    maf = pd.read_csv(MC3, sep="\t", usecols=USE_COLS, low_memory=False)
    print(f"  {len(maf):,} total rows")

    # Keep coding SNVs of interest
    maf = maf[
        maf["Variant_Classification"].isin(KEEP_VARIANTS)
        & (maf["Variant_Type"] == "SNP")
    ].copy()
    print(f"  {len(maf):,} rows after Missense/Silent SNV filter")

    # Map sample -> patient -> cancer acronym -> PathwayAtlas name
    barcode = maf["Tumor_Sample_Barcode"].astype(str)
    maf = maf[barcode.str.len() >= 15].copy()
    barcode = maf["Tumor_Sample_Barcode"].astype(str)
    maf["sampleID"] = barcode.str[:15]
    patient = barcode.str[:12]
    acronym = patient.map(patient_map)
    maf = maf[acronym.notna()].copy()
    maf["acronym"] = acronym[acronym.notna()].values
    maf["name"] = maf["acronym"].map(acronym_to_name)
    maf = maf[maf["name"].notna()].copy()
    print(f"  {len(maf):,} rows mapped to a cancer type")

    # dNdScv-ready frame
    out = pd.DataFrame({
        "sampleID": maf["sampleID"],
        "chr":      maf["Chromosome"].astype(str).str.replace(r"^chr", "", regex=True),
        "pos":      maf["Start_Position"],
        "ref":      maf["Reference_Allele"],
        "mut":      maf["Tumor_Seq_Allele2"],
        "gene":     maf["Hugo_Symbol"],
        "name":     maf["name"],
        "acronym":  maf["acronym"],
    })

    cols = ["sampleID", "chr", "pos", "ref", "mut", "gene"]

    # Per-cancer files
    for name, grp in out.groupby("name"):
        grp[cols].to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"    {name}.csv: {len(grp):,} rows")

    # COAD + READ -> coadread (PathwayAtlas pools them)
    cr = out[out["acronym"].isin(["COAD", "READ"])]
    if not cr.empty:
        cr[cols].to_csv(OUT_DIR / "coadread.csv", index=False)
        print(f"    coadread.csv: {len(cr):,} rows (COAD+READ pooled)")

    # Pan-cancer
    out[cols].to_csv(OUT_DIR / "pan_cancer.csv", index=False)
    print(f"    pan_cancer.csv: {len(out):,} rows")

    print("Done.")


if __name__ == "__main__":
    main()
