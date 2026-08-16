# PathwayAtlas2 thesis context

The project uses ESM-1b to score predicted protein-variant effects, contrasts cancer-patient variants with a background mutation model, aggregates distributions at pathway level, and calculates distances per cancer type to prioritize cancer-specific pathogenic pathways.

## Code-to-method map

- `p1_*`--`p3_*`: variants, sequences, background SNVs, and disorder.
- `p4_*`: ESM-1b embeddings and log probabilities.
- `p5_*`: ClinVar-based pathogenicity calibration.
- `p6*`: coverage and pathway filtering.
- `p7_*`: bootstrap comparisons and FDR correction.
- `p9_*`--`p17_*`: summaries, survival, clustering, prioritization, interface, age, gene-level, and subtype analyses.

Verify this map against code. `data/` and `results/` are normally ignored; `plots/` and `figures/` contain visual assets. `definitions.py` has a machine-dependent `BASE_P`, so use CLI overrides for external outputs.
