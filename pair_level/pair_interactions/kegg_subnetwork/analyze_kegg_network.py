"""Find KEGG-supported subnetworks of the pan-cancer IntAct network."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import networkx as nx

from match_kgml import STRONG, evidence, find_clusters, pair, parse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "functional_network"))
from functional_network_figures import PALETTE

from plot_kegg_network import plot_network


def read_network(path):
    network = json.loads(path.read_text())
    names = {node["data"]["id"]: node["data"]["name"] for node in network["elements"]["nodes"]}
    graph = nx.Graph()
    graph.add_nodes_from(sorted(names))
    for edge in network["elements"]["edges"]:
        data = edge["data"]
        a, b, score = data["source"], data["target"], data["mi_score"]
        if a not in names or b not in names or not 0 <= score <= 1:
            raise ValueError(f"Invalid edge {data}")
        if a != b:
            graph.add_edge(a, b, weight=max(score, graph.get_edge_data(a, b, {}).get("weight", 0)))
    return network, names, graph


def read_pathways(path):
    with path.open(newline="") as handle:
        return {row["pathway"]: row for row in csv.DictReader(handle)
                if re.fullmatch(r"hsa[0-9]{5}", row["pathway"])}


def search(pathways, archive, graph, min_genes, min_fraction, allow_two_step):
    clusters, edge_evidence, inventory = [], {}, []
    for pid, score in sorted(pathways.items()):
        # Fail on missing inputs to avoid silently underreporting pathway matches.
        raw = archive.read(f"{pid}.kgml")
        diagram = parse(raw, pid)
        matches = evidence(diagram, graph)
        strict = find_clusters(graph, matches, min_genes, 1, False)
        accepted = find_clusters(graph, matches, min_genes, min_fraction, allow_two_step)
        edge_evidence[pid] = matches
        for index, cluster in enumerate(accepted, 1):
            cluster.update(cluster_id=f"{pid}.{index}", pathway_id=pid, pathway_name=diagram.attrib["title"],
                           camel_delta_means=float(score["delta_means"]), camel_q=float(score["q_value"]),
                           map_genes=len({g for node in diagram.findall("entry[@type='gene']")
                                          for g in node.get("name", "").split() if g.startswith("hsa:")}))
            clusters.append(cluster)
        inventory.append(dict(pathway_id=pid, pathway_name=diagram.attrib["title"],
                              sha256=hashlib.sha256(raw).hexdigest(),
                              strict_clusters=len(strict), reported_clusters=len(accepted),
                              strong_pairs=sum(any(row["kind"] in STRONG for row in records)
                                               for records in matches.values()),
                              two_step_only_pairs=sum(all(row["kind"] == "two_step" for row in records)
                                                      for records in matches.values())))
    return clusters, edge_evidence, inventory


def overview_clusters(clusters, limit):
    """Choose a readable set of examples without discarding overlapping results."""
    ranked = sorted(clusters, key=lambda c: (-len(c["strong"]), -len(c["genes"]),
                                            len(c["weak"]) + len(c["unmatched"]),
                                            c["map_genes"], c["cluster_id"]))
    selected = []
    for row in ranked:
        if len(selected) == limit:
            break
        if any(len(row["genes"] & other["genes"]) / len(row["genes"] | other["genes"]) >= 0.65
               for other in selected):
            continue
        selected.append(row)
        row.update(overview_label=str(len(selected)), overview_color=PALETTE[len(selected) - 1])
    return selected


def write_csv(path, columns, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def export(out, network, names, graph, clusters, edge_evidence, selected, settings):
    node_clusters, edge_clusters = defaultdict(list), defaultdict(lambda: defaultdict(list))
    edge_rows = []
    for cluster in clusters:
        cid, pid = cluster["cluster_id"], cluster["pathway_id"]
        for gene in cluster["genes"]:
            node_clusters[gene].append(cid)
        for kind in ("strong", "weak", "unmatched"):
            for a, b in sorted(cluster[kind]):
                records = edge_evidence[pid].get((a, b), [])
                records = [r for r in records if (r["kind"] in STRONG and kind == "strong")
                           or (r["kind"] == "two_step" and kind == "weak")]
                edge_rows.append(dict(cluster_id=cid, pathway_id=pid, source=a, target=b,
                                      source_name=names[a], target_name=names[b],
                                      mi_score=graph[a][b]["weight"], support=kind,
                                      kegg_evidence=json.dumps(records, separators=(",", ":"))))
                edge_clusters[(a, b)][kind].append(cid)
    write_csv(out / "cluster_edges.csv", ["cluster_id", "pathway_id", "source", "target", "source_name",
                                          "target_name", "mi_score", "support", "kegg_evidence"], edge_rows)

    columns = ["cluster_id", "pathway_id", "pathway_name", "n_genes", "n_strong", "n_two_step",
               "n_unmatched", "strong_fraction", "map_genes", "camel_delta_means", "camel_q",
               "overview_label", "overview_color", "gene_ids", "gene_names"]
    rows = []
    for c in clusters:
        row = {key: c.get(key, "") for key in columns}
        n_strong, n_weak, n_unmatched = (len(c[key]) for key in ("strong", "weak", "unmatched"))
        row.update(n_genes=len(c["genes"]), n_strong=n_strong, n_two_step=n_weak, n_unmatched=n_unmatched,
                   strong_fraction=n_strong / (n_strong + n_weak + n_unmatched),
                   gene_ids="|".join(sorted(c["genes"])),
                   gene_names="|".join(sorted(names[gene] for gene in c["genes"])))
        rows.append(row)
    write_csv(out / "pathway_clusters.csv", columns, rows)

    for node in network["elements"]["nodes"]:
        data = node["data"]
        gene = data["id"]
        data["kegg_cluster_ids"] = "|".join(node_clusters[gene])
        data["kegg_pathway_ids"] = "|".join(sorted({cid.split(".")[0] for cid in node_clusters[gene]}))
        highlights = [c for c in selected if gene in c["genes"]]
        data["overview_clusters"] = "|".join(c["overview_label"] for c in highlights)
        data["overview_border"] = highlights[0]["overview_color"] if highlights else "#26343e"
        data["overview_border_width"] = 2.8 if highlights else 1.1

    selected_ids = {c["cluster_id"] for c in selected}
    for edge in network["elements"]["edges"]:
        data = edge["data"]
        supports = edge_clusters[pair(data["source"], data["target"])]
        for kind in ("strong", "weak", "unmatched"):
            data[f"kegg_{kind}_clusters"] = "|".join(supports[kind])
        data["overview_support"] = next((kind for kind in ("strong", "weak")
                                         if selected_ids.intersection(supports[kind])), "background")

    network["style"].extend([
        {"selector": "node", "style": {"border-color": "data(overview_border)",
                                       "border-width": "data(overview_border_width)"}},
        {"selector": 'edge[overview_support = "strong"]',
         "style": {"line-color": "#304e70", "opacity": 0.9}},
        {"selector": 'edge[overview_support = "weak"]',
         "style": {"line-color": "#815b99", "line-style": "dashed", "opacity": 0.85}},
    ])
    network["data"]["name"] = "CAMEL pan-cancer IntAct network with KEGG subnetworks"
    network["metadata"]["kegg_matching"] = settings
    network["metadata"]["kegg_clusters"] = [
        {key: row[key] for key in ("cluster_id", "pathway_id", "pathway_name",
                                  "overview_label", "overview_color", "gene_ids")} for row in rows]
    write_json(out / "pan_cancer_kegg_network.cyjs", network)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", type=Path,
                        default=HERE.parent / "pair_interactions_output/pan_cancer_intact_cytoscape.cyjs")
    parser.add_argument("--pathway-results", type=Path, default=ROOT / "results/filtered_distances/pan_cancer.csv")
    parser.add_argument("--kgml-zip", type=Path, default=HERE / "kegg_human_kgml.zip")
    parser.add_argument("--output-dir", type=Path, default=HERE)
    parser.add_argument("--min-genes", type=int, default=3)
    parser.add_argument("--min-strong-fraction", type=float, default=2 / 3)
    parser.add_argument("--disable-two-step", action="store_true")
    parser.add_argument("--overview-limit", type=int, default=8)
    args = parser.parse_args()
    if (args.min_genes < 3 or not 0 < args.min_strong_fraction <= 1
            or not 1 <= args.overview_limit <= len(PALETTE)):
        parser.error("Require min-genes >= 3, 0 < min-strong-fraction <= 1 and overview-limit in palette range")
    network, names, graph = read_network(args.network)
    pathways = read_pathways(args.pathway_results)
    if not pathways:
        parser.error("No human KEGG pathway IDs found in pathway results")
    settings = dict(min_genes=args.min_genes, min_strong_fraction=args.min_strong_fraction,
                    two_step=not args.disable_two_step, overview_limit=args.overview_limit)
    with ZipFile(args.kgml_zip) as archive:
        clusters, edge_evidence, inventory = search(pathways, archive, graph, args.min_genes,
                                                   args.min_strong_fraction, not args.disable_two_step)
    selected = overview_clusters(clusters, args.overview_limit)
    positions = {node["data"]["id"]: (node["position"]["x"], node["position"]["y"])
                 for node in network["elements"]["nodes"]}
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "pathway_scan.csv", list(inventory[0]), inventory)
    export(out, network, names, graph, clusters, edge_evidence, selected, settings)
    plot_network(out, network, names, selected, positions)
    counts = Counter(c["pathway_id"] for c in clusters)
    print(f"{len(names)} genes, {len(network['elements']['edges'])} edges, {len(pathways)} maps, "
          f"{len(clusters)} clusters across {len(counts)} pathways "
          f"({sum(row['strict_clusters'] for row in inventory)} exact strict clusters).")


if __name__ == "__main__":
    main()
