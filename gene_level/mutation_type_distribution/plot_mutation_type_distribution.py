"""Compare per-gene mutation-type percentages across the CAMEL pan-cancer groups."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from scipy.stats import false_discovery_control, fisher_exact
from urllib3.util.retry import Retry

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))

from definitions import CANCER_FULLNAME, CANCER_STUDIES_DICT, COLOR_MAP

RESULTS = PROJECT / "results/gene_level_results/pan_cancer_gene_distances.csv"
SOURCE_STUDIES = PROJECT / "data/cbio/tcga_studies_with_sequences"
API = "https://www.cbioportal.org/api"
FDR_CUTOFF = 0.05
PAGE_SIZE = 20_000
GROUPS = ("Pathogenic", "Benign")
MUTATION_TYPES = {
    "Missense": ("Missense_Mutation",),
    "Indel": ("Frame_Shift", "Frame_Shift_Del", "Frame_Shift_Ins", "In_Frame_Del", "In_Frame_Ins"),
    "Nonsense": ("Nonsense_Mutation",),
    "Splice": ("Splice_Site", "Splice_Region"),
    "Synonymous": ("Silent",),
    "Other": (),
}
TYPE_LABELS = {
    raw_type.casefold(): label
    for label, raw_types in MUTATION_TYPES.items()
    for raw_type in raw_types
}


def cohort_studies():
    studies = list(dict.fromkeys(
        study
        for cancer in CANCER_FULLNAME
        for study in CANCER_STUDIES_DICT.get(cancer, ())
    ))
    missing = [study for study in studies if not (SOURCE_STUDIES / f"{study}.csv").is_file()]
    if missing:
        raise ValueError(f"Missing original cohort input files for {', '.join(missing)}")
    return studies


def significant_genes():
    genes = pd.read_csv(RESULTS, usecols=["gene_id", "q_value", "delta_means"])
    genes = genes.loc[
        genes["q_value"].between(0, FDR_CUTOFF, inclusive="left")
        & np.isfinite(genes["delta_means"])
    ].copy()
    genes["entrez_id"] = genes["gene_id"].str.removeprefix("hsa:").astype(int)
    genes["group"] = np.where(genes["delta_means"].gt(0), *GROUPS)
    return genes.set_index("entrez_id", verify_integrity=True)["group"]


def fetch_study(study, genes, cache_dir):
    cache = cache_dir / f"{study}.json.gz"
    if cache.is_file():
        with gzip.open(cache, "rt") as stream:
            return json.load(stream)

    retry = Retry(
        total=4, backoff_factor=1,
        status_forcelist=(429, 500, 502, 503, 504), allowed_methods={"POST"},
    )
    rows = []
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        page = 0
        while True:
            response = session.post(
                f"{API}/molecular-profiles/{study}_mutations/mutations/fetch",
                params={"projection": "SUMMARY", "pageSize": PAGE_SIZE, "pageNumber": page},
                json={"sampleListId": f"{study}_all", "entrezGeneIds": genes},
                timeout=(15, 120),
            )
            response.raise_for_status()
            mutations = response.json()
            for mutation in mutations:
                if mutation["studyId"] != study:
                    raise ValueError(f"Unexpected study in mutation results for {study}")
                rows.append([
                    mutation["entrezGeneId"], mutation["patientId"],
                    mutation["chr"], mutation["referenceAllele"], mutation["variantAllele"],
                    mutation.get("proteinChange") or "", mutation.get("mutationType") or "",
                ])
            if len(mutations) < PAGE_SIZE:
                break
            page += 1

    temporary = cache.with_suffix(".part")
    with gzip.open(temporary, "wt") as stream:
        json.dump(rows, stream, separators=(",", ":"))
    temporary.replace(cache)
    return rows


def count_mutations(studies, genes, cache_dir):
    gene_ids = sorted(genes.index.tolist())
    cache_key = sha256(json.dumps(gene_ids).encode()).hexdigest()[:16]
    cache_dir = cache_dir / cache_key
    cache_dir.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    raw_types = Counter()
    seen = set()
    with ThreadPoolExecutor(max_workers=6) as executor:
        downloads = {study: executor.submit(fetch_study, study, gene_ids, cache_dir) for study in studies}
        # The cohort merge keeps the first call for a patient and variant across studies.
        for study in studies:
            rows = downloads.pop(study).result()
            for *key, raw_type in rows:
                identity = tuple(key)
                if identity in seen:
                    continue
                seen.add(identity)
                counts[key[0], TYPE_LABELS.get(raw_type.casefold(), "Other")] += 1
                raw_types[raw_type] += 1
            print(f"{study}: {len(rows):,} calls before deduplication", flush=True)

    by_gene = pd.Series(counts, dtype=int).unstack(fill_value=0)
    by_gene = by_gene.reindex(columns=list(MUTATION_TYPES), fill_value=0)
    by_gene = by_gene.loc[:, by_gene.sum().gt(0)]
    missing = genes.index.difference(by_gene.index)
    if len(missing):
        print(f"Significant Entrez IDs without mutation records: {missing.tolist()}")
    covered_genes = genes.loc[by_gene.index]
    print(f"{len(seen):,} distinct patient–variant calls. Mutation types: {dict(raw_types.most_common())}")
    fractions = by_gene.div(by_gene.sum(axis=1), axis=0)
    means = fractions.groupby(covered_genes).mean().reindex(GROUPS)
    np.testing.assert_allclose(means.sum(axis=1), 1)
    pooled_counts = by_gene.groupby(covered_genes).sum().reindex(GROUPS)
    return means, covered_genes.value_counts(), pooled_counts


def test_mutation_types(pooled_counts):
    """Compare each mutation type against all other calls in the two groups."""
    totals = pooled_counts.sum(axis=1)
    p_values = {}
    for mutation_type, calls in pooled_counts.items():
        table = np.column_stack([calls, totals - calls])
        p_values[mutation_type] = fisher_exact(table, alternative="two-sided").pvalue
    tests = pd.DataFrame({"p_value": pd.Series(p_values)})
    tests["q_value"] = false_discovery_control(tests["p_value"].to_numpy(), method="bh")
    return tests


def plot_distribution(means, group_sizes, tests, num_studies, output):
    fig, ax = plt.subplots(figsize=(10, 5.3), layout="constrained")
    positions = np.arange(len(means.columns))
    width = 0.36
    for group, offset in zip(GROUPS, (-width / 2, width / 2), strict=True):
        values = means.loc[group]
        bars = ax.bar(
            positions + offset, values, width=width, color=COLOR_MAP[group.lower()], alpha=0.6,
            label=f"Pan-cancer {group.lower()} genes (n={group_sizes[group]:,})",
        )
        ax.bar_label(bars, labels=[f"{value:.1%}" for value in values], padding=3, fontsize=9)
    for position, mutation_type in enumerate(means.columns):
        q_value = tests.at[mutation_type, "q_value"]
        stars = "*" * sum(q_value < threshold for threshold in (0.05, 0.01, 0.001))
        if stars:
            left, right = position - width / 2, position + width / 2
            bottom = means[mutation_type].max() + 0.050
            top = bottom + 0.012
            ax.plot([left, left, right, right], [bottom, top, top, bottom], color="#333333", linewidth=1)
            ax.text(position, top + 0.003, stars, ha="center", va="bottom", fontsize=11)
    ax.set(
        xticks=positions, xticklabels=means.columns,
        xlabel="Mutation type", ylabel="Mean percentage of mutations per gene",
        ylim=(0, means.to_numpy().max() + 0.12),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False)
    ax.set_title(
        f"Mutation types in pan-cancer genes\n{num_studies} cohort studies · CAMEL q < {FDR_CUTOFF:g}",
        loc="left", pad=12,
    )
    fig.supxlabel(
        "Two-sided Fisher exact tests on pooled mutation counts (type vs. all other types). "
        "BH-adjusted q: * < 0.05, ** < 0.01, *** < 0.001.",
        fontsize=9,
    )
    fig.savefig(output, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True, help="Directory for downloaded study records.")
    args = parser.parse_args()
    studies = cohort_studies()
    genes = significant_genes()
    means, group_sizes, pooled_counts = count_mutations(studies, genes, args.cache_dir)
    tests = test_mutation_types(pooled_counts)
    print(means.to_string(float_format=lambda fraction: f"{fraction:.2%}"))
    print(tests.to_string(float_format=lambda value: f"{value:.3g}"))
    plot_distribution(means, group_sizes, tests, len(studies), HERE / "pan_cancer_mutation_type_distribution.png")


if __name__ == "__main__":
    main()
