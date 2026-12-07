"""Match observed protein pairs to a human KEGG diagram."""

from collections import defaultdict
from functools import cache
from itertools import combinations, product
from xml.etree import ElementTree as ET

import networkx as nx


STRONG = {"relation", "complex"}
DIRECTIONAL = {
    "activation", "inhibition", "expression", "repression", "phosphorylation",
    "dephosphorylation", "glycosylation", "ubiquitination", "methylation", "state change",
}
INDIRECT = {"indirect effect", "compound", "hidden compound", "missing interaction"}


def pair(a, b):
    return tuple(sorted((a, b)))


def parse(raw, pid):
    root = ET.fromstring(raw)
    if root.tag != "pathway" or root.get("name") != f"path:{pid}" or root.get("org") != "hsa":
        raise ValueError(f"Expected human KEGG map {pid}")
    return root


def evidence(diagram, observed):
    """Project KEGG support onto observed pairs, retaining the original entries."""
    entries = {item.attrib["id"]: item for item in diagram.findall("entry")}

    @cache
    def members(entry_id):
        entry = entries[entry_id]
        if entry.get("type") == "gene":
            return frozenset(g for g in entry.get("name", "").split() if g.startswith("hsa:"))
        return frozenset(g for c in entry.findall("component") for g in members(c.attrib["id"]))

    matches = defaultdict(list)

    def add(a, b, record):
        # Genes listed in one box can be alternatives. Require unambiguous
        # assignment of the endpoints to the two distinct entries.
        for u, v in sorted(product(members(a) - members(b), members(b) - members(a))):
            if observed.has_edge(u, v):
                matches[pair(u, v)].append({**record, "source_gene": u, "target_gene": v})

    for entry_id, entry in entries.items():
        if entry.get("type") == "group":
            for a, b in combinations((c.attrib["id"] for c in entry.findall("component")), 2):
                add(a, b, {"kind": "complex", "group": entry_id, "entries": [a, b]})

    links = defaultdict(list)
    for rel in diagram.findall("relation"):
        if rel.get("type") != "PPrel":
            continue
        a, b = rel.attrib["entry1"], rel.attrib["entry2"]
        subtypes = sorted(s.attrib["name"] for s in rel.findall("subtype"))
        if a == b or not members(a) or not members(b) or INDIRECT.intersection(subtypes):
            continue
        directed = bool(DIRECTIONAL.intersection(subtypes))
        record = {"kind": "relation", "entries": [a, b], "subtypes": subtypes, "directed": directed}
        add(a, b, record)
        links[a].append((b, record, True, not directed))
        links[b].append((a, record, not directed, True))

    visible = set(observed)
    for middle, neighbors in links.items():
        if entries[middle].get("type") != "gene" or members(middle) & visible:
            continue
        for (a, first, to_a, from_a), (b, second, to_b, from_b) in combinations(neighbors, 2):
            if a == b:
                continue
            if from_a and to_b:
                start, end, records = a, b, [first, second]
            elif from_b and to_a:
                start, end, records = b, a, [second, first]
            else:
                continue
            add(start, end, {"kind": "two_step", "entries": [start, middle, end],
                            "intermediate_genes": sorted(members(middle)), "relations": records})
    return matches


def find_clusters(observed, matches, min_genes, min_fraction, allow_two_step):
    """Return maximal qualifying components of the supported IntAct graph."""
    strict = nx.Graph()
    relaxed = nx.Graph()
    for endpoints, records in sorted(matches.items()):
        if any(row["kind"] in STRONG for row in records):
            strict.add_edge(*endpoints)
        relaxed.add_edge(*endpoints)

    # Keep the strict components as candidates when a relaxed merge fails.
    graphs = (strict, relaxed) if allow_two_step else (strict,)
    candidates = {frozenset(c) for graph in graphs for c in nx.connected_components(graph)}
    accepted = []
    for genes in sorted(candidates, key=lambda c: (-len(c), sorted(c))):
        if len(genes) < min_genes or any(genes <= row["genes"] for row in accepted):
            continue
        edges = {pair(u, v) for u, v in observed.subgraph(genes).edges if u != v}
        strong = {edge for edge in edges if strict.has_edge(*edge)}
        weak = {edge for edge in edges - strong if allow_two_step and relaxed.has_edge(*edge)}
        if len(strong) >= 2 and len(strong) / len(edges) >= min_fraction:
            accepted.append({"genes": genes, "strong": strong, "weak": weak,
                             "unmatched": edges - strong - weak})
    return accepted
