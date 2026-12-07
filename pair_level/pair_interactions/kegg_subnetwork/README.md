# KEGG-supported subnetworks in the pan-cancer IntAct network

This analysis retained the original layout and all 264 CAMEL-significant genes and 276 IntAct edges. It scanned 175 human KEGG pathway diagrams from the original CAMEL pathway set and found 37 overlapping clusters across 25 pathways. These clusters span 43 network genes. Six clusters include a two-step match. The strict comparison, requiring every internal IntAct edge to match a KEGG relation or complex, yielded 28 clusters.

| Example shown in the network | Genes | KEGG relation or complex | Two-step | Other |
| --- | ---: | ---: | ---: | ---: |
| Wnt signaling | 10 | 9 | 1 | 0 |
| MAPK signaling | 9 | 7 | 1 | 0 |
| Hippo signaling | 5 | 6 | 0 | 0 |
| Cell cycle | 7 | 5 | 1 | 0 |
| Cellular senescence | 7 | 5 | 1 | 1 |

## How the match works

- Match each observed IntAct pair against a single human KEGG KGML diagram. Strong support requires a protein–protein relation (`PPrel`) or two distinct components of a KEGG complex. A box containing several gene IDs can represent alternatives. The two endpoints must map unambiguously to distinct entries. Compound-mediated and indirect annotations, missing-interaction marks, gene-expression links, and enzyme succession do not supply strong support.
- Allow a two-step match through one KEGG gene entry whose entire gene set is absent from the IntAct network. Both legs must be eligible protein–protein relations, with compatible directions where the subtype implies one. This labels an existing IntAct edge and leaves the intermediate outside the plotted network.
- Find connected components of the strongly supported edges, and again with the two-step edges added. A candidate needs at least three genes, at least two strongly supported pairs, and strong support on at least two-thirds of its internal IntAct pairs. All unique internal non-self pairs count in the denominator. If the larger relaxed component fails, its strong components remain eligible. The output keeps the maximal qualifying components for each pathway.
- KEGG direction and relation subtypes are recorded in the edge evidence. Matching is at the gene-pair level because the IntAct graph is undirected. A match supports correspondence with the diagram and leaves the specific biochemical mechanism, direction in IntAct, and activity in tumors untested. Complex membership can represent indirect physical association.

The eight overview labels prioritize the number of strongly supported pairs, cluster size, fewer weak or unmatched pairs, and smaller KEGG maps. A ranked cluster is skipped in the overview if its gene-set Jaccard similarity with an already plotted cluster is at least 0.65. All 37 clusters appear in the tables and the CYJS annotations. Cluster CAMEL columns report the existing full-pathway estimates. They are not test statistics for the subnetworks.

## Outputs

- [Network PDF](pan_cancer_kegg_network.pdf), [SVG](pan_cancer_kegg_network.svg), and [PNG](pan_cancer_kegg_network.png) show the original IntAct graph with colored contours and edge support for the eight overview clusters.
- [Cytoscape network](pan_cancer_kegg_network.cyjs) preserves the original nodes, edges, layout, and CAMEL values. The node and edge tables carry pipe-delimited cluster IDs. Colored node borders identify the first plotted cluster for nodes with overlapping memberships.
- [Pathway clusters](pathway_clusters.csv) lists genes, support counts, and the full-pathway CAMEL Δμ and q-value for every cluster.
- [Cluster edge evidence](cluster_edges.csv) includes MIscore, the support class, and the KEGG entry IDs, relation subtypes, or complex components used to classify each internal pair. An empty evidence array denotes an unmatched internal edge.
- [Pathway scan](pathway_scan.csv) records the results and KGML checksum for each scanned map. The [KGML cache](kegg_human_kgml.zip) holds the exact inputs, fetched from the [KEGG REST API](https://www.kegg.jp/kegg/rest/keggapi.html) on 2026-11-29. The 42 KEGG module IDs in the CAMEL pathway table are outside the human pathway-diagram scan. [KEGG KGML format](https://www.kegg.jp/kegg/xml/docs/)

## Reproduce

Run from the repository root with the packages in this folder’s `requirements.txt` available.

```bash
python3 -B pair_level/pair_interactions/kegg_subnetwork/analyze_kegg_network.py
```

For the strict comparison, add `--disable-two-step --min-strong-fraction 1 --output-dir /tmp/pathwayatlas-kegg-strict`. Change the allowance through `--min-strong-fraction` and `--disable-two-step`.
