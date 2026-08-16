# Downloading all cBioPortal TCGA mutations studies

from cbio_api import CbioApi
from definitions import INSTITUTIONS

if __name__ == '__main__':
    # Initialize cBioPortal API
    cbio = CbioApi()

    for institution in INSTITUTIONS:
        # Download all TCGA study mutations
        print(f"Downloading all cBioPortal {institution.upper()} mutations studies...")
        cbio.download_all_study_mutations(institution=institution)
