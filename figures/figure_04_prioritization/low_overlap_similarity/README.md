# Low Overlap Similarity

**Script:** `low_overlap_similarity.py`
**Output:** `low_overlap_similarity_heatmap.png`, `low_overlap_similarity_matrix.csv`

## What the matrix shows

- **Rows**: Bailey et al. (2018) known cancer pathways
- **Columns**: top 50 non-Bailey pathways ranked by maximum contrast score with any Bailey row
- **Color**: effect similarity − gene overlap. Warm (red) = behaves like a known cancer pathway but shares few genes → independently acting novel candidates. Cool (blue) = dissimilar behavior.

Both axes are hierarchically clustered so related pathways group together.

## Source matrices

Precomputed by `plots/p12B_pathway_effect_vs_similarity.py`:
- `pathway_effect_similarity_matrix.csv` — normalized L2 similarity of Δμ profiles across cancers
- `pathway_overlap_fraction_matrix.csv` — gene overlap coefficient (|A∩B| / min(|A|, |B|))
