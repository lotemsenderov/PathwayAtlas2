# dNdScv Pathway Mutation-Burden Test vs PathwayAtlas

A pathway-level mutation-burden baseline built from **real dNdScv** gene-level
output, compared side-by-side with PathwayAtlas.

The two methods ask different questions:

- **PathwayAtlas:** are the missense mutations in this pathway unusually *pathogenic*?
- **Burden test:** are there *more* missense mutations in this pathway than a
  neutral coding-mutation model expects?

## Pipeline (run in order, from the repo root)

1. **`preprocess_mc3.py`** — turns the TCGA MC3 MAF
   (`data/tcga_include_synonyms/mc3.v0.2.8.PUBLIC.maf.gz`) into per-cancer
   dNdScv input tables. Keeps coding SNVs (`Missense_Mutation`, `Silent`) so
   dNdScv can calibrate the neutral background from synonymous mutations.
   Cancer files are named with PathwayAtlas conventions via `s2_cancer_to_mine`
   (e.g. `LAML`→`aml`, `OV`→`hgsoc`); COAD+READ are pooled into `coadread`.
   → `data/tcga_include_synonyms/per_cancer/{cancer}.csv`

2. **`run_dndscv.R`** — runs dNdScv (RefCDS hg19, matching the MC3 build) per
   cancer and saves the gene-level `sel_cv` selection table.
   → `results/dndscv/{cancer}.csv`

3. **`burden_test.py`** — aggregates dNdScv gene results to pathways and
   compares with PathwayAtlas.

## How the burden baseline is computed

Per-gene expected missense count (tutorial §3):

```
expected_gene = n_mis / wmis_cv          # wmis_cv = covariate-corrected dN/dS
```

Per pathway, over its covered genes:

```
obs = Σ n_mis
exp = Σ (n_mis / wmis_cv)
O/E = obs / exp
p   = P(X ≥ obs | X ~ Poisson(exp))      # poisson.sf(obs-1, exp)
q   = BH-correction across pathways within each cancer
```

A pathway is tested only if ≥40% of its genes map to a dNdScv RefCDS gene
(`PATHWAY_COVERAGE_THRESHOLD = 40%`). The final comparison is an inner join with
`results/filtered_distances/`, which is itself already 40%-coverage filtered, so
the PathwayAtlas mutation-coverage threshold is enforced on both sides.

## Inputs

| File | Description |
|---|---|
| `results/dndscv/{cancer}.csv` | dNdScv `sel_cv` gene-level table (`gene_name`, `n_mis`, `wmis_cv`, `pmis_cv`, `qmis_cv`, …) |
| `data/kegg/filtered_pathway_id_to_metadata.pickle` | Filtered pathway → KEGG gene-id list |
| `data/kegg_raw/genes/hsa_{id}.pickle` | KEGG gene id → HGNC symbol(s), to match dNdScv gene names |
| `results/filtered_distances/{cancer}.csv` | PathwayAtlas results for the comparison |

## Outputs

| File | Description |
|---|---|
| `burden_results.csv` | Full (cancer, pathway) table: `n_obs`, `n_exp`, `o_e_ratio`, `p_burden`, `q_burden`, `q_value`, `delta_means` |
| `scatter_pan_cancer.png` / `.csv` | Pan-cancer scatter of PathwayAtlas vs burden significance (+ top pathways) |
| `scatter_panel_top9.png` / `.csv` | 3×3 panel for the 9 cancers with the most PathwayAtlas-significant pathways |

## Interpretation note

The Poisson pathway test is deliberately simple and **liberal**: with the large
mutation counts seen pan-cancer, even a modest enrichment (O/E ≈ 1.1) yields a
tiny q-value, because the Poisson model has no overdispersion term (dNdScv uses
a negative-binomial model at the gene level for exactly this reason). As a
result the burden test flags a large fraction of pathways.

The informative signal is the **contrast**: pathways significant for burden but
*not* for PathwayAtlas are passenger-mutation-heavy (e.g. *Olfactory
transduction*: q_burden ≈ 5e-64 but PathwayAtlas q ≈ 1.0). PathwayAtlas
correctly suppresses these because the mutations, while numerous, are not
pathogenic.
