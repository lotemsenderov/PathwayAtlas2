"""Export pan-cancer CAMEL gene results with driver status, protein length, and GO terms.

gene_length_aa is the number of amino acids in the cached KEGG sequence.
num_mutations counts the scored pan-cancer mutation records used by CAMEL.
The GO columns contain comma-separated term names. The GO Slim columns use
the most specific generic slim ancestors of each annotation. Blank cells mean
there are no annotations or no applicable slim terms for that column.
"""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import cache
import gzip
from itertools import groupby
from pathlib import Path
import pickle
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from definitions import KEGG_GENES_P, MSK_TYPES, OUTSIDE_MSK, RESULTS_GENE_LEVEL_P, UNCLASSIFIED
from gene_level.mutsig_gene_types import match_mutsig_drivers

KNOWN_ASSOCIATIONS = HERE.parent / "data" / "known_associations"
MSK_LIST = KNOWN_ASSOCIATIONS / "MSK_cancerGeneList.tsv"
GO_DIR = KNOWN_ASSOCIATIONS / "go"
GO_COLUMNS = {"F": "go_molecular_function", "C": "go_cellular_component"}
GO_SLIM_COLUMNS = {"F": "go_slim_molecular_function", "C": "go_slim_cellular_component"}
GO_SLIM_NAMESPACES = {"molecular_function", "cellular_component"}
GO_SLIM_ROOTS = {"GO:0003674", "GO:0005575"}

# Symbols carried by the original export for genes with blank CAMEL names.
LEGACY_SYMBOLS = {
    "hsa:110384692": "C4A_2",
    "hsa:158405": "KIAA1958",
    "hsa:400499": "APOLTP",
    "hsa:57456": "KIAA1143",
    "hsa:57481": "KIAA1210",
    "hsa:57536": "KIAA1328",
    "hsa:57691": "KIAA1586",
    "hsa:57710": "KIAA1614",
    "hsa:85379": "KIAA1671",
    "hsa:90231": "KIAA2013",
    "hsa:9674": "KIAA0040",
    "hsa:9729": "KIAA0408",
    "hsa:9764": "KIAA0513",
    "hsa:9778": "KIAA0232",
}


def gene_length(gene_id):
    path = Path(KEGG_GENES_P) / f"{gene_id.replace(':', '_')}.pickle"
    try:
        with path.open("rb") as handle:
            sequence = pickle.load(handle).get("aa_seq")
    except FileNotFoundError:
        return None
    return len(sequence) if sequence else None


def load_go_ontology(ontology_path):
    names = {}
    alternate_ids = {}
    namespaces = {}
    parents = {}
    slim_ids = set()
    with ontology_path.open(encoding="utf-8") as ontology:
        for has_content, stanza in groupby(ontology, key=lambda line: bool(line.strip())):
            if not has_content or next(stanza).strip() != "[Term]":
                continue
            fields = defaultdict(list)
            for line in stanza:
                key, _, value = line.rstrip().partition(": ")
                fields[key].append(value)
            if "true" in fields["is_obsolete"]:
                continue

            go_id = fields["id"][0]
            names[go_id] = fields["name"][0]
            for alternate in fields["alt_id"]:
                alternate_ids[alternate.split()[0]] = go_id
            namespace = fields["namespace"][0]
            if namespace not in GO_SLIM_NAMESPACES:
                continue

            namespaces[go_id] = namespace
            parents[go_id] = {value.split()[0] for value in fields["is_a"]}
            parents[go_id].update(
                value.split()[1] for value in fields["relationship"] if value.startswith("part_of ")
            )
            if go_id not in GO_SLIM_ROOTS and any(
                value.split()[0] == "goslim_generic" for value in fields["subset"]
            ):
                slim_ids.add(go_id)

    @cache
    def ancestors(go_id):
        result = set()
        for parent in parents[go_id]:
            parent = alternate_ids.get(parent, parent)
            if namespaces.get(parent) == namespaces[go_id]:
                result.add(parent)
                result.update(ancestors(parent))
        return result

    slim_names = {}
    for go_id in namespaces:
        candidates = ({go_id} | ancestors(go_id)) & slim_ids
        # Keep the most specific slim terms along every relevant branch.
        most_specific = candidates.difference(*(ancestors(candidate) for candidate in candidates))
        slim_names[go_id] = frozenset(names[candidate] for candidate in most_specific)

    for alternate, go_id in alternate_ids.items():
        names[alternate] = names[go_id]
        if go_id in slim_names:
            slim_names[alternate] = slim_names[go_id]
    return names, slim_names


def load_go_annotations(entrez_ids, go_dir=GO_DIR):
    term_names, slim_names = load_go_ontology(go_dir / "go-basic.obo")
    wanted_ids = set(entrez_ids.dropna())
    by_symbol = defaultdict(set)
    by_accession = defaultdict(set)
    with (go_dir / "hgnc_complete_set_2026-07-03.txt").open(encoding="utf-8", newline="") as hgnc:
        for record in csv.DictReader(hgnc, delimiter="\t"):
            entrez_id = record["entrez_id"]
            if entrez_id not in wanted_ids or record["status"] != "Approved":
                continue
            by_symbol[record["symbol"]].add(entrez_id)
            for accession in record["uniprot_ids"].split("|"):
                if accession:
                    by_accession[accession].add(entrez_id)

    annotations = {column: defaultdict(set) for column in (*GO_COLUMNS.values(), *GO_SLIM_COLUMNS.values())}
    no_matches = frozenset()
    with gzip.open(go_dir / "HUMAN-uniprot.gaf.gz", "rt", encoding="utf-8") as gaf:
        for line in gaf:
            if line.startswith("!"):
                continue
            _, accession, symbol, qualifier, go_id, _, evidence, _, aspect, _ = line.split("\t", 9)
            if aspect not in GO_COLUMNS or evidence == "ND" or "NOT" in qualifier.split("|"):
                continue
            name = term_names.get(go_id)
            if name is None:
                continue
            matches = by_accession.get(accession, no_matches) | by_symbol.get(symbol, no_matches)
            slim_terms = slim_names.get(go_id, ())
            for entrez_id in matches:
                annotations[GO_COLUMNS[aspect]][entrez_id].add(name)
                annotations[GO_SLIM_COLUMNS[aspect]][entrez_id].update(slim_terms)

    return {
        column: {entrez_id: ",".join(sorted(terms)) for entrez_id, terms in by_gene.items()}
        for column, by_gene in annotations.items()
    }


def main():
    results_path = Path(RESULTS_GENE_LEVEL_P) / "pan_cancer_gene_distances.csv"
    genes = pd.read_csv(
        results_path,
        usecols=["gene_id", "gene_name", "p_value", "q_value", "delta_means", "num_mutations"],
        float_precision="round_trip",
    ).rename(columns={"gene_id": "hsa_id", "gene_name": "hugo_symbol"})

    msk = pd.read_csv(MSK_LIST, sep="\t", usecols=["Entrez Gene ID", "Gene Type"], dtype="string")
    msk_ids = msk["Entrez Gene ID"].str.strip().dropna()
    msk_types = msk.loc[msk_ids.index, "Gene Type"].str.strip().str.upper().replace(MSK_TYPES)
    msk_types = msk_types.replace("", pd.NA).fillna(UNCLASSIFIED).set_axis(msk_ids)
    entrez_ids = genes["hsa_id"].str.extract(r"^hsa:(\d+)$", expand=False)
    genes["in_msk"] = entrez_ids.isin(msk_ids).astype(int)
    genes["msk_group"] = entrez_ids.map(msk_types).fillna(OUTSIDE_MSK)
    symbols = genes["hugo_symbol"].fillna(genes["hsa_id"].map(LEGACY_SYMBOLS))
    genes["hugo_symbol"] = symbols
    genes["in_mutsig"] = match_mutsig_drivers(symbols).astype("Int64").where(symbols.notna())
    with ThreadPoolExecutor(max_workers=16) as pool:
        lengths = list(pool.map(gene_length, genes["hsa_id"]))
    genes["gene_length_aa"] = pd.array(lengths, dtype="Int64")
    for column, annotations in load_go_annotations(entrez_ids).items():
        genes[column] = entrez_ids.map(annotations).fillna("")

    columns = [
        "hsa_id", "hugo_symbol", "p_value", "q_value", "delta_means",
        "in_msk", "in_mutsig", "msk_group", "gene_length_aa", "num_mutations",
        *GO_COLUMNS.values(), *GO_SLIM_COLUMNS.values(),
    ]
    genes.sort_values("hsa_id").to_csv(HERE / "pan_cancer_genes.csv", columns=columns, index=False)


if __name__ == "__main__":
    main()
