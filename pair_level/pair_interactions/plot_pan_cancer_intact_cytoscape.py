"""Prepare a Cytoscape IntAct network of significant pan-cancer CAMEL genes."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_hex

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from definitions import COLOR_MAP, KEGG_GENES_P, RESULTS_GENE_LEVEL_P

RESULTS = Path(RESULTS_GENE_LEVEL_P) / "pan_cancer_gene_distances.csv"
INTERACTIONS = HERE / "intact_human_ppi_miscore_ge_0_6.csv"
HGNC = ROOT / "data" / "known_associations" / "go" / "hgnc_complete_set_2026-07-03.txt"
OUTPUTS = HERE / "pair_interactions_output"
STEM = "pan_cancer_intact_cytoscape"
FDR = 0.05
MIN_MISCORE = 0.6


def cached_accessions(gene_id):
    path = Path(KEGG_GENES_P) / f"{gene_id.replace(':', '_')}.pickle"
    try:
        with path.open("rb") as handle:
            record = pickle.load(handle)
    except FileNotFoundError:
        return gene_id, ()
    identifiers = record.get("uniprot_id") or {}
    return gene_id, chain((identifiers.get("primary"),), identifiers.get("secondary") or ())


def map_intact_accessions(gene_ids, intact_accessions, hgnc_path):
    candidates = defaultdict(set)
    with ThreadPoolExecutor(max_workers=16) as workers:
        for gene_id, accessions in workers.map(cached_accessions, gene_ids):
            for accession in accessions:
                if accession and accession.split("-", 1)[0] in intact_accessions:
                    candidates[accession.split("-", 1)[0]].add(gene_id)

    # HGNC also identifies loci outside the analysis, so conflicting accessions stay ambiguous.
    reference = pd.read_csv(hgnc_path, sep="\t", usecols=["entrez_id", "uniprot_ids"], dtype="string").dropna()
    for entrez_id, uniprot_ids in reference.itertuples(index=False, name=None):
        for accession in uniprot_ids.split("|"):
            canonical = accession.split("-", 1)[0]
            if canonical in intact_accessions:
                candidates[canonical].add(f"hsa:{entrez_id}")

    genes = set(gene_ids)
    unique = {accession: next(iter(ids)) for accession, ids in candidates.items() if len(ids) == 1}
    return {accession: gene for accession, gene in unique.items() if gene in genes}, sum(
        len(ids) > 1 for ids in candidates.values()
    )


def load_network(results_path, interactions_path, hgnc_path):
    results = pd.read_csv(results_path, usecols=["gene_id", "gene_name", "delta_means", "q_value"])
    results = results.set_index("gene_id", verify_integrity=True)
    ppi = pd.read_csv(interactions_path, usecols=[
        "uniprot_a", "uniprot_b", "max_intact_miscore",
        "has_direct_interaction_evidence", "has_physical_association_evidence",
    ])
    ppi = ppi.loc[ppi["max_intact_miscore"].between(MIN_MISCORE, 1)].dropna(subset=["uniprot_a", "uniprot_b"])
    a = ppi["uniprot_a"].str.split("-", n=1).str[0]
    b = ppi["uniprot_b"].str.split("-", n=1).str[0]
    accession_map, ambiguous = map_intact_accessions(results.index, set(a) | set(b), hgnc_path)
    significant = results["q_value"].between(0, FDR, inclusive="left")
    significant_genes = results.index[significant]
    source, target = a.map(accession_map), b.map(accession_map)
    retained = source.isin(significant_genes) & target.isin(significant_genes)
    mapped = ppi.loc[retained].assign(source=source.loc[retained], target=target.loc[retained])
    mapped[["source", "target"]] = np.sort(mapped[["source", "target"]].to_numpy(), axis=1)
    edges = mapped.groupby(["source", "target"], as_index=False).agg(
        mi_score=("max_intact_miscore", "max"),
        direct_interaction=("has_direct_interaction_evidence", "any"),
        physical_association=("has_physical_association_evidence", "any"),
        protein_pairs=("max_intact_miscore", "size"),
    )
    interacting_genes = edges[["source", "target"]].to_numpy().ravel()
    nodes = results.loc[results.index.isin(interacting_genes)].copy()
    if not np.isfinite(nodes["delta_means"]).all():
        raise ValueError("Significant genes must have finite delta means for the color mapping.")
    names = nodes["gene_name"].astype("string").str.strip().replace("", pd.NA)
    nodes["name"] = names.fillna(nodes.index.to_series())
    nodes["label"] = nodes["name"]
    print(f"Mapped {len(nodes):,} significant genes and {len(edges):,} edges. Ambiguous accessions excluded: {ambiguous:,}.",
          flush=True)
    return nodes, edges


def layout_positions(nodes, edges):
    """Reserve layout space for labelled nodes, including genes with only self-interactions."""
    # Self-interactions do not change layout connectivity.
    links = edges.loc[edges["source"].ne(edges["target"]), ["source", "target"]]
    linked = set(links.to_numpy().ravel())
    connected = nodes.loc[nodes.index.isin(linked)]
    numeric_ids = {gene_id: index for index, gene_id in enumerate(connected.index)}
    lines = [
        'graph {',
        'graph [overlap=prism, pack=true, start=42];',
        'node [label="", shape=box, fixedsize=true, width=0.18, height=0.18];',
    ]
    for gene_id, label in connected["label"].items():
        width = max(0.58, (len(label) * 7.0 + 17) / 72)
        dimensions = f" [width={width:.3f}, height=0.53]" if label else ""
        lines.append(f"{numeric_ids[gene_id]}{dimensions};")
    lines.extend(f"{numeric_ids[a]} -- {numeric_ids[b]};" for a, b in links.itertuples(index=False, name=None))
    layout = subprocess.run(["sfdp", "-Tplain"], input="\n".join([*lines, "}"]),
                            capture_output=True, text=True, check=True, timeout=300)
    ids = connected.index
    positions = {}
    for line in layout.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] == "node":
            positions[ids[int(fields[1])]] = {"x": 72 * float(fields[2]), "y": -72 * float(fields[3])}
    if len(positions) != len(connected):
        raise ValueError("Graphviz did not position every connected gene.")

    # Place genes with only self-interactions below the connected components.
    isolates = nodes.loc[~nodes.index.isin(positions)].sort_values("name")
    width = max((max(p["x"] for p in positions.values()) if positions else 0), 600)
    max_y = max((p["y"] for p in positions.values()), default=0)
    step_x = max(78, 7 * int(isolates["label"].str.len().max()) + 17) if len(isolates) else 78
    columns = max(1, int(width // step_x))
    for index, gene_id in enumerate(isolates.index):
        row, column = divmod(index, columns)
        positions[gene_id] = {"x": 35 + column * step_x, "y": max_y + 72 + row * 38}
    return positions


def cytoscape_graph(nodes, edges, positions):
    limit = max(1e-9, float(nodes["delta_means"].abs().max()))
    colors = [COLOR_MAP["benign"], "#ffffff", COLOR_MAP["pathogenic"]]
    color_map = LinearSegmentedColormap.from_list("camel_delta", colors, N=1025)
    edge_nodes = set(edges[["source", "target"]].to_numpy().ravel())
    cy_nodes = []
    for gene_id, row in nodes.iterrows():
        data = {
            "id": gene_id, "name": row["name"], "label": row["label"],
            "delta_means": row["delta_means"], "q_value": row["q_value"],
            "significant": True,
            "color": to_hex(color_map((row["delta_means"] / limit + 1) / 2)),
            "has_within_cohort_edge": gene_id in edge_nodes,
        }
        cy_nodes.append({"data": data, "position": positions[gene_id]})

    cy_edges = [{"data": {"id": f"ppi-{i}", **row}} for i, row in enumerate(edges.to_dict(orient="records"))]
    style = [
        {"selector": "node", "style": {
            "shape": "ellipse", "width": 16, "height": 16, "background-color": "data(color)",
            "border-width": 1.1, "border-color": "#26343e",
            "label": "data(label)", "font-family": "DejaVu Sans, sans-serif", "font-size": 10,
            "color": "#1e2933", "text-valign": "bottom", "text-halign": "center", "text-margin-y": 2,
            "text-outline-width": 1.1, "text-outline-color": "#ffffff",
        }},
        {"selector": "edge", "style": {
            "curve-style": "bezier", "line-color": "#63758a", "opacity": 0.39,
            "width": f"mapData(mi_score, {MIN_MISCORE}, 1, 0.55, 3.2)",
        }},
    ]
    return {
        "data": {"name": "Pan-cancer IntAct interaction network"},
        "elements": {"nodes": cy_nodes, "edges": cy_edges},
        "style": style,
        "metadata": {
            "fdr": FDR, "min_miscore": MIN_MISCORE, "delta_limit": limit,
            "colors": colors, "significant_nodes": len(nodes),
            "nodes_without_within_cohort_edges": int((~nodes.index.isin(edge_nodes)).sum()),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--interactions", type=Path, default=INTERACTIONS)
    parser.add_argument("--hgnc", type=Path, default=HGNC)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS)
    args = parser.parse_args()

    nodes, edges = load_network(args.results, args.interactions, args.hgnc)
    if nodes.empty:
        parser.error("No IntAct interactions were retained among significant pan-cancer genes.")
    positions = layout_positions(nodes, edges)
    graph = cytoscape_graph(nodes, edges, positions)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{STEM}.cyjs"
    output.write_text(json.dumps(graph, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"{graph['metadata']['significant_nodes']:,} significant genes. Saved {output}.", flush=True)


if __name__ == "__main__":
    main()
