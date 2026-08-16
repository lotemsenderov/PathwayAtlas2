# The cBioPortal API class

from definitions import *
import pandas as pd
from bravado.client import SwaggerClient
import os
import numpy as np
import requests

snake_format = lambda s: s.replace(' ', '_').replace('-', '_').lower()

class CbioApi:
    """api for cbio portal"""
    # cbio is portal for cancer genomics data

    def __init__(self, ):
        """Constructor for Cbio"""
        cbioportal = SwaggerClient.from_url(CBIO_API_URL,
                                            config={"validate_requests": False, "validate_responses": False,
                                                    "validate_swagger_spec": False})
        for a in dir(cbioportal):
            cbioportal.__setattr__(snake_format(a), cbioportal.__getattr__(a))
        self.api = cbioportal

    @staticmethod
    def set_cbio_api_call():
        cbioportal = SwaggerClient.from_url(CBIO_API_URL,
                                            config={"validate_requests": False, "validate_responses": False,
                                                    "validate_swagger_spec": False})
        for a in dir(cbioportal):
            cbioportal.__setattr__(snake_format(a), cbioportal.__getattr__(a))
        return cbioportal

    def get_sample_cancer_type(self, study_id, sample_id):
        data = self.api.Clinical_Data.getAllClinicalDataOfSampleInStudyUsingGET(studyId=study_id,
                                                                                sampleId=sample_id,
                                                                                attributeId='CANCER_TYPE')
        return snake_format(data.result()[0].value)

    def download_all_study_mutations(self, institution='tcga'):
        """
        Downloads mutations for all TCGA studies and saves them as CSV files in path defined by CBIO_MUTATION_STUDIES.
        """
        all_studies = self.api.Studies.getAllStudiesUsingGET().result()
        target_studies = [study for study in all_studies if institution in study.studyId.lower()]
        num_studies = len(target_studies)

        print(f"Downloading mutations for {num_studies} studies from {institution.upper()}...")

        for i, study in enumerate(target_studies):
            study_id = study.studyId
            print(f"    Downloading mutations for study: {study_id}")

            # cBioPortal's GET mutations endpoint now requires entrezGeneId server-side, so a sample-list-only
            # query 400s. The POST .../mutations/fetch endpoint with a sampleListId body still works for this.
            mutations = self.api.mutations.fetchMutationsInMolecularProfileUsingPOST(
                molecularProfileId=f"{study_id}_mutations",
                # {study_id}_mutations gives default mutations profile for study
                mutationFilter={"sampleListId": f"{study_id}_all"},  # {study_id}_all includes all samples
                projection="DETAILED")  # include gene info
            output_path = pjoin(CBIO_P, f"{institution}_studies/{study_id}.csv")

            if os.path.exists(output_path):
                print(f"{study_id} mutations already downloaded ({i+1}/{num_studies}).")
            else:
                try:
                    self.study_to_csv(mutations, str(output_path))
                    print(f"    Saved {study_id}.csv ({i+1}/{num_studies}).")
                    # Download clinical data for the study
                    self.fetch_clinical_data(study_id, institution)
                except Exception as e:
                    print(f"    Skipping {study_id} due to error: {e}")


    @staticmethod
    def study_to_csv(results, output_path='', remove_duplicates=True):
        """
        :param remove_duplicates:
        :param output_path:
        :param results: bravado.http_future.HttpFuture object
        """
        mutations = results.result()
        data = [(m.chr, m.startPosition, m.endPosition, m.referenceAllele, m.variantAllele, m.gene.hugoGeneSymbol,
                 m.proteinChange, m.patientId, m.uniquePatientKey, m.sampleId, m.studyId, m.ncbiBuild)
                for m in mutations if m.mutationType == MISSENSE_MUTATION]
        df = pd.DataFrame.from_records(data, columns=STUDY_COLUMNS)
        #  drop duplicate mutations of the same patient
        #  mutations can repeat in the same patient in the same study if there are multiple samples per patient
        if remove_duplicates:
            df.drop_duplicates(keep='first', inplace=True, ignore_index=True, subset=MUTATION_STUDY_COLUMNS + ['PatientKey'])
        if output_path:
            df.to_csv(output_path)

    def get_mutation_type_counts(self, study_id, remove_duplicates=True):
        """
        Fetches all mutations for a study (no mutationType filtering, unlike study_to_csv) and
        tallies how many mutations fall into each mutationType (Missense_Mutation, Nonsense_Mutation, etc).
        :param study_id: cBioPortal study ID
        :param remove_duplicates: drop duplicate mutations of the same patient, same convention as study_to_csv
        :return: pd.Series mapping mutationType -> mutation count
        """
        # cBioPortal's GET mutations endpoint now requires entrezGeneId server-side, so a sample-list-only
        # query 400s. The POST .../mutations/fetch endpoint with a sampleListId body still works for this.
        mutations = self.api.mutations.fetchMutationsInMolecularProfileUsingPOST(
            molecularProfileId=f"{study_id}_mutations",
            mutationFilter={"sampleListId": f"{study_id}_all"},
            projection="DETAILED").result()
        data = [(m.chr, m.referenceAllele, m.variantAllele, m.gene.hugoGeneSymbol, m.proteinChange,
                 m.patientId, m.mutationType) for m in mutations]
        df = pd.DataFrame.from_records(data, columns=DUPLICATE_EXCLUSION_COLUMNS + ['MutationType'])
        if remove_duplicates:
            df.drop_duplicates(keep='first', inplace=True, ignore_index=True, subset=DUPLICATE_EXCLUSION_COLUMNS)
        return df['MutationType'].value_counts()

    def download_mutation_type_counts(self, institution='tcga', force=False):
        """
        Downloads and caches per-mutation-type counts for all studies of the given institution.
        Saves one CSV per study to CBIO_MUTATION_TYPE_COUNTS_P (skips studies already cached unless force=True).
        """
        all_studies = self.api.Studies.getAllStudiesUsingGET().result()
        target_studies = [study for study in all_studies if institution in study.studyId.lower()]
        num_studies = len(target_studies)
        os.makedirs(CBIO_MUTATION_TYPE_COUNTS_P, exist_ok=True)

        print(f"Downloading mutation type counts for {num_studies} studies from {institution.upper()}...")

        for i, study in enumerate(target_studies):
            study_id = study.studyId
            output_path = pjoin(CBIO_MUTATION_TYPE_COUNTS_P, f"{study_id}.csv")

            if os.path.exists(output_path) and not force:
                print(f"    {study_id} mutation type counts already downloaded ({i+1}/{num_studies}).")
                continue

            try:
                counts = self.get_mutation_type_counts(study_id)
                counts.rename_axis('MutationType').rename('Count').to_csv(output_path, header=True)
                print(f"    Saved mutation type counts for {study_id} ({i+1}/{num_studies}).")
            except Exception as e:
                print(f"    Skipping {study_id} due to error: {e}")

    def cancer_types_dict(self):
        """
        :return: dict {cancer_type : cbio_short_name}
        """
        all_types = self.api.Cancer_Types.getAllCancerTypesUsingGET().result()
        return {snake_format(cancer_type.name): cancer_type.shortName for cancer_type in all_types}

    def all_studies_by_keyword(self, keyword, outpath=''):
        """
        :param keyword: abbreviated cancer type
        :param outpath: path to save results
        :return: all studies with samples of cancer_type == keyword
        """
        studies = self.api.Studies.getAllStudiesUsingGET(keyword=keyword).result()
        #  make sure cancer type is correct
        studies = [study for study in studies if study.cancerTypeId == keyword]
        study_ids = [study.studyId for study in studies]
        study_names = [study.name for study in studies]
        if outpath:
            with open(outpath, 'w+') as file:
                for id, name in zip(study_ids, study_names):
                    file.write(f"{name} \t {id}\n")
        return study_ids, study_names

    def get_cancer_type(self, cancer_short_name: str) -> str:
        """
        :param cancer_short_name: str abbreviated cancer type
        :return: full cancer type name
        """
        all_types = self.api.Cancer_Types.getAllCancerTypesUsingGET().result()
        for cancer_type in all_types:
            if cancer_type.shortName.lower() == cancer_short_name:
                return cancer_type.name
        return ''

    def get_cancer_short_name(self, cancer_type: str) -> str:
        """
        :param cancer_type: str full cancer type name
        :return: abbreviated cancer type name
        """
        all_types = self.api.Cancer_Types.getAllCancerTypesUsingGET().result()
        for cancer_t in all_types:
            if cancer_t.name.lower() == cancer_type.lower():
                return cancer_t.shortName
        return ''


    def fetch_clinical_data(self, study_id, institution, base="https://www.cbioportal.org/api"):
        # Sample-level clinical data (where CANCER_TYPE_DETAILED usually lives)
        sample_resp = requests.get(
            f"{base}/studies/{study_id}/clinical-data",
            params={"clinicalDataType": "SAMPLE", "projection": "DETAILED"}
        ).json()
        sample_df = pd.DataFrame(sample_resp)

        # Patient-level clinical data
        patient_resp = requests.get(
            f"{base}/studies/{study_id}/clinical-data",
            params={"clinicalDataType": "PATIENT", "projection": "DETAILED"}
        ).json()
        patient_df = pd.DataFrame(patient_resp)


        # Pivot both from long to wide format (one row per sample/patient, one column per attribute)
        sample_wide = sample_df.pivot_table(
            index=["patientId", "sampleId"],
            columns="clinicalAttributeId",
            values="value",
            aggfunc="first"
        ).reset_index()

        patient_wide = patient_df.pivot_table(
            index="patientId",
            columns="clinicalAttributeId",
            values="value",
            aggfunc="first"
        ).reset_index()

        patient_path = pjoin(CBIO_RAW_P, f"{institution}_clinical_data", f"patient_{institution}/{study_id}.csv")
        sample_path = pjoin(CBIO_RAW_P, f"{institution}_clinical_data", f"sample_{institution}/{study_id}.csv")
        patient_wide.to_csv(patient_path, index=False)
        sample_wide.to_csv(sample_path, index=False)
