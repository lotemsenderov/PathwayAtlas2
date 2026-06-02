Sanchez-Vega recall heatmap — cell meanings
===========================================

This directory contains scripts and outputs for the Sanchez‑Vega et al. (2018)
recall analysis. The heatmap uses color codes for recall status; two special
cell colors may appear as grey/white and are explained below.

- Grey cells (`#cccccc`): "KEGG pathway not in analysis" — the KEGG pathway(s)
  that proxy the Sanchez‑Vega canonical pathway were not present in the
  PathwayAtlas filtered results for that cancer type.
- Very light grey cells (`#e8e8e8`): "No KEGG mapping" — no mapping exists
  between the Sanchez‑Vega pathway name and a KEGG pathway.
- White cells (`#f9f9f9`): SV alteration frequency below threshold
  (default: 10%) — the pathway is altered in too few samples for recall to
  be expected, so it is not counted as analysed.




Data from:
https://pmc.ncbi.nlm.nih.gov/articles/PMC6070353/#SM

