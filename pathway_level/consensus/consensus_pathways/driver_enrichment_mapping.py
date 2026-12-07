"""Compare pan-cancer PathwayAtlas effects with verified Bailey driver overlap."""

import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import false_discovery_control

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from definitions import DATA_P, FILTERED_KEGG_PATHWAY_METADATA_FILE, FILTERED_RESULTS_DISTANCES_P

if __package__:
    from .s2_mapping import pathway_name_to_hsa_ids
    from ..matched_scatter_plot import save_scatter
else:
    from PathwayAtlas2.figures.figure_03_validation.consensus.s2_mapping import pathway_name_to_hsa_ids
    from PathwayAtlas2.pathway_level.consensus.matched_scatter_plot import save_scatter

OUT_DIR = HERE / "driver_enrichment_output"
N_PERMUTATIONS = 10_000
RANDOM_SEED = 42
FDR_THRESHOLD = 0.05


def read_pickle(path):
    with Path(path).open("rb") as stream:
        return pickle.load(stream)


def resolve_drivers(drivers, universe):
    db = Path(DATA_P)
    cache = read_pickle(db / "kegg/hugo_to_kegg_hsa_cache.pickle")
    records = db / "kegg_raw/genes"
    primary_names = {}
    assignments = []
    for gene, score in drivers.items():
        candidates = sorted(set(cache.get(gene) or []) & universe)
        for kid in candidates:
            if kid not in primary_names:
                path = records / (kid.replace(":", "_") + ".pickle")
                if not path.is_file():
                    primary_names[kid] = None
                    continue
                record = read_pickle(path)
                names = record["ref_names"] if isinstance(record, dict) else record.ref_names
                primary_names[kid] = names[0].strip().rstrip(",").upper() if names else None
        matches = [kid for kid in candidates if primary_names[kid] == gene]
        if len(matches) == 1:
            status = "matched"
        elif len(matches) > 1:
            status = "ambiguous primary symbol"
        elif candidates:
            status = "no verified primary symbol among tested genes"
        else:
            status = "no cached candidate among tested genes"
        assignments.append({
            "driver_symbol": gene,
            "consensus_score": score,
            "kegg_gene_id": matches[0] if len(matches) == 1 else None,
            "status": status,
            "candidate_kegg_ids_in_universe": "; ".join(candidates),
            "exact_primary_symbol_matches": "; ".join(matches),
        })
    return pd.DataFrame(assignments)


def test_overlap(gene_sets, driver_ids):
    universe = sorted(set.union(*gene_sets))
    index = {gene: i for i, gene in enumerate(universe)}
    member_rows = []
    member_columns = []
    for row, members in enumerate(gene_sets):
        member_rows.extend([row] * len(members))
        member_columns.extend(index[gene] for gene in members)
    membership = csr_matrix(
        (np.ones(len(member_columns), dtype=np.int32), (member_rows, member_columns)),
        shape=(len(gene_sets), len(universe)),
    )
    degree = np.asarray(membership.sum(axis=0)).ravel()
    # Bins contain genes annotated to 1, 2-3, 4-7, 8-15, ... tested entries.
    strata = np.floor(np.log2(degree)).astype(int)
    driver_columns = [index[gene] for gene in sorted(driver_ids)]
    observed = np.asarray(membership[:, driver_columns].sum(axis=1)).ravel()
    pools = [
        (np.flatnonzero(strata == level), count)
        for level, count in sorted(Counter(strata[driver_columns]).items())
    ]
    exceedances = np.zeros(len(gene_sets), dtype=np.int64)
    total_hits = np.zeros(len(gene_sets), dtype=np.int64)
    rng = np.random.default_rng(RANDOM_SEED)
    for start in range(0, N_PERMUTATIONS, 500):
        batch_size = min(500, N_PERMUTATIONS - start)
        sampled = np.zeros((len(universe), batch_size), dtype=np.int32)
        for col in range(batch_size):
            for pool, count in pools:
                sampled[rng.choice(pool, count, replace=False), col] = 1
        simulated = membership @ sampled
        total_hits += simulated.sum(axis=1)
        exceedances += (simulated >= observed[:, None]).sum(axis=1)
    p_value = (exceedances + 1) / (N_PERMUTATIONS + 1)
    return observed, total_hits / N_PERMUTATIONS, p_value, false_discovery_control(p_value)


def plot_overlap(pathways):
    pathways = pathways.dropna(subset=["mean_driver_consensus_score"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    expected = pathways["expected_driver_count"]
    observed = pathways["driver_count"]
    excess = pathways["excess_driver_count"]
    effect = pathways["delta_means"]
    scores = pathways["mean_driver_consensus_score"]
    camel_significant = pathways["camel_significant"]
    enriched = pathways["driver_enrichment_fdr"] < FDR_THRESHOLD
    significant_scores = scores[camel_significant]
    score_colors = matplotlib.cm.ScalarMappable(
        norm=matplotlib.colors.Normalize(significant_scores.min(), significant_scores.max()),
        cmap="viridis",
    )
    limit = max(expected.max(), observed.max()) * 1.04
    axes[0].plot([0, limit], [0, limit], linestyle="--", color="#8a949c", linewidth=1)
    axes[1].axvline(0, linestyle="--", color="#8a949c", linewidth=1)
    axes[1].axhline(0, linestyle=":", color="#8a949c", linewidth=1)
    for ax, x, y in [(axes[0], expected, observed), (axes[1], excess, effect)]:
        ax.scatter(x[~camel_significant], y[~camel_significant], s=28,
                   color="#adb5bd", linewidths=0)
        ax.scatter(x[camel_significant], y[camel_significant], s=28,
                   color=score_colors.to_rgba(significant_scores), linewidths=0)
        ax.scatter(x[enriched], y[enriched], s=62, facecolors="none",
                   edgecolors="#20242b", linewidths=1.1, zorder=3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set(xlabel="Expected driver count", ylabel="Observed driver count")
    axes[1].set(xlabel="Observed - expected driver count",
                ylabel=r"CAMEL pathogenicity score ($\Delta\mu$)")
    legend = [
        Line2D([], [], marker="o", linestyle="none", color="#adb5bd",
               label=f"CAMEL FDR(p-value) ≥ {FDR_THRESHOLD:g}"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none", color="#20242b",
               label=f"Pathway enrichment FDR(p-value) < {FDR_THRESHOLD:g}"),
    ]
    fig.legend(handles=legend, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.colorbar(score_colors, ax=axes, pad=0.03,
                 label=f"Mean Bailey consensus score")
    fig.savefig(OUT_DIR / "driver_enrichment.pdf")
    fig.savefig(OUT_DIR / "driver_enrichment.png", dpi=300)
    plt.close(fig)


def main():
    s1 = pd.read_csv(HERE.parent / "Table_S1.csv")
    pancan = s1.loc[s1["Cancer"].str.strip().str.upper().eq("PANCAN")].copy()
    pancan["Gene"] = pancan["Gene"].str.strip().str.upper()
    pancan["Consensus Score"] = pd.to_numeric(pancan["Consensus Score"], errors="coerce")
    drivers = pancan.groupby("Gene")["Consensus Score"].mean()
    s2 = pd.read_csv(HERE.parent / "Table_S2.csv")
    s2 = s2.loc[s2["Cancer type"].str.strip().str.upper().eq("PANCAN")].dropna(subset=["Pathway"]).copy()
    s2["Gene"] = s2["Gene"].str.strip().str.upper()
    s2["Pathway"] = s2["Pathway"].str.strip()
    categories = s2.groupby("Gene")["Pathway"].agg(lambda values: sorted(set(values))).to_dict()
    manual_ids = {hid for cat in s2["Pathway"] for hid in (pathway_name_to_hsa_ids.get(cat) or [])}

    results = pd.read_csv(Path(FILTERED_RESULTS_DISTANCES_P) / "pan_cancer.csv")
    results = results.dropna(subset=["delta_means", "q_value", "p_value"]).sort_values("pathway").copy()
    results = results.rename(columns={"p_value": "camel_p_value", "q_value": "camel_fdr"})
    results["camel_significant"] = results["camel_fdr"] < FDR_THRESHOLD
    metadata = read_pickle(FILTERED_KEGG_PATHWAY_METADATA_FILE)
    gene_sets = [set(metadata[hid]["genes_ids"]) for hid in results["pathway"]]
    universe = set.union(*gene_sets)
    audit = resolve_drivers(drivers, universe)
    members = audit.dropna(subset=["kegg_gene_id"]).set_index("kegg_gene_id", verify_integrity=True)
    if members.empty:
        raise ValueError("No Bailey drivers resolved to genes in the tested pathways and modules.")
    overlaps = [sorted(gs.intersection(members.index)) for gs in gene_sets]
    observed, expected, p_value, fdr = test_overlap(gene_sets, set(members.index))
    results["kegg_entry_type"] = results["pathway"].map(lambda hid: metadata[hid]["type"])
    results["kegg_member_count"] = [len(gs) for gs in gene_sets]
    results["manually_mapped_s2"] = results["pathway"].isin(manual_ids)
    results["driver_count"] = observed
    results["expected_driver_count"] = expected
    results["excess_driver_count"] = observed - expected
    results["driver_enrichment_p_value"] = p_value
    results["driver_enrichment_fdr"] = fdr
    results["driver_kegg_ids"] = ["; ".join(ids) for ids in overlaps]
    results["scored_driver_count"] = [members.loc[ids, "consensus_score"].count() for ids in overlaps]
    results["mean_driver_consensus_score"] = [members.loc[ids, "consensus_score"].mean() for ids in overlaps]
    symbols = [sorted(members.loc[ids, "driver_symbol"]) for ids in overlaps]
    results["driver_symbols"] = ["; ".join(genes) for genes in symbols]
    results["s2_categories_of_member_drivers"] = [
        "; ".join(sorted({cat for gene in genes for cat in categories.get(gene, [])}))
        for genes in symbols
    ]

    enriched = results["driver_enrichment_fdr"] < FDR_THRESHOLD
    manual = results["manually_mapped_s2"]
    summary = {
        "cohort": "PANCAN",
        "driver_source": "Bailey et al. (2018), Table S1",
        "tested_entries": len(results),
        "tested_entries_by_type": results["kegg_entry_type"].value_counts().to_dict(),
        "background_gene_count": len(universe),
        "input_driver_count": len(audit),
        "exact_primary_symbol_matches_in_background": len(members),
        "resolution_status_counts": audit["status"].value_counts().to_dict(),
        "manual_s2_mapped_entries": int(manual.sum()),
        "entries_with_at_least_two_drivers": int((observed >= 2).sum()),
        "enriched_entries": int(enriched.sum()),
        "enriched_entries_outside_manual_mapping": int((enriched & ~manual).sum()),
        "camel_significant_entries": int(results["camel_significant"].sum()),
        "camel_significant_and_driver_enriched_entries": int((results["camel_significant"] & enriched).sum()),
        "null_model": "Sample the same number of genes without replacement per bin of KEGG membership "
                      "count (1, 2-3, 4-7, ...), from the union of tested entries.",
        "permutations": N_PERMUTATIONS,
        "random_seed": RANDOM_SEED,
        "fdr_threshold": FDR_THRESHOLD,
    }
    OUT_DIR.mkdir(exist_ok=True)
    audit["s2_categories"] = audit["driver_symbol"].map(lambda gene: "; ".join(categories.get(gene, [])))
    audit.to_csv(OUT_DIR / "driver_id_audit.csv", index=False)
    results.sort_values(["driver_enrichment_fdr", "excess_driver_count", "pathway"],
                        ascending=[True, False, True]).to_csv(OUT_DIR / "pathway_driver_overlap.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_overlap(results)
    # plot with y axis as -log10(FDR)
    save_scatter(
        results["delta_means"],
        -np.log10(results["camel_fdr"].clip(lower=1e-300)),
        results["mean_driver_consensus_score"],
        enriched,
        output_stem=OUT_DIR / "scatter_pancan_driver_enriched_fdr",
        names=results["pathway_name"].fillna(results["pathway"]),
        background_label=f"Other tested entries (n={(~enriched).sum()})",
        highlight_label=f"Driver enrichment FDR(p-value) < {FDR_THRESHOLD:g} (n={enriched.sum()})",
        fdr_label="CAMEL FDR(p-value)",
        score_label="Mean Bailey consensus score",
        cutoff=FDR_THRESHOLD,
    )
    # plot with y axis as -log10(p-value)
    save_scatter(
        results["delta_means"],
        -np.log10(results["camel_p_value"].clip(lower=1e-300)),
        results["mean_driver_consensus_score"],
        enriched,
        output_stem=OUT_DIR / "scatter_pancan_driver_enriched_p_value",
        names=results["pathway_name"].fillna(results["pathway"]),
        background_label=f"Other tested entries (n={(~enriched).sum()})",
        highlight_label=f"Driver enrichment FDR(p-value) < {FDR_THRESHOLD:g} (n={enriched.sum()})",
        fdr_label="CAMEL p-value",
        score_label="Mean Bailey consensus score",
        cutoff=FDR_THRESHOLD,
    )
    print(f"Saved {len(results)} tested entries and {enriched.sum()} driver enrichments to {OUT_DIR}")


if __name__ == "__main__":
    main()
