#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PathwayAtlas2 Analysis Summarizer with GPT-5 (structured outputs + caching)

This script iterates through statistical result CSVs in the PathwayAtlas results folder,
summarizes significant pathways using GPT, and streams results to a consolidated CSV.

For each cancer type, it:
1. Takes the top 20 significant pathways (q_value <= 0.05) based on delta_means.
2. Enriches each pathway with its actual gene symbols (via KEGG REST API, cached locally).
3. Calls GPT-5 with web search enabled to extract biology-grounded, cited insights.
4. Caches GPT responses to avoid redundant API calls.
5. Appends insights to a master CSV.
"""

import os
import sys
import csv
import time
import json
import argparse
import glob
from pathlib import Path
from typing import Dict, Any, Optional, List

import pandas as pd
import requests as http_requests
from openai import OpenAI
from pydantic import BaseModel

from definitions import RESULTS_DISTANCES_P, RESULTS_P, KEGG_PATHWAY_METADATA_FILE

# ------------------ Config ------------------

MODEL = os.getenv("OPENAI_MODEL", "gpt-5")
API_KEY = os.getenv("OPENAI_API_KEY")

SYSTEM_PROMPT = """You are an expert cancer biologist and computational genomics researcher with deep knowledge of the primary literature.

You will be provided with statistical results (Delta Means - positive for pathogenic shifts, negative for benign shifts; Q-values (from FDR), gene coverage metrics of the dataset) for biological pathways enriched in a specific cancer cohort. Each pathway also includes its key member genes.
Your task is to extract, summarize, and contextualize the most statistically significant and biologically interesting pathways, with a primary focus on novel findings.

For each pathway, provide a rigorous, evidence-based analysis:
1. Explain WHY a positive Delta Mean (pathogenic shift: tumor selection or pathway activation) or negative Delta Mean (benign shift: suppression or metabolic rerouting) is relevant to that specific cancer's biology. Reference specific genes from the provided gene list where relevant.
2. Propose a specific mechanistic hypothesis grounded in real experimental or clinical evidence.
3. Support every claim with real, verifiable citations from high-impact peer-reviewed journals (Nature, Science, Cell, Nature Cancer, Cancer Cell, Nature Medicine, NEJM, PNAS, Genome Research, Molecular Cell, etc.).
   - Cite real papers per pathway using the format: Author et al., Journal, Year (PMID: XXXXXXXX).
   - Only cite papers you are confident exist. Do NOT hallucinate or fabricate references. Use highly-cited, well-known studies when possible.
   - Prioritize recent studies (2015–present) and landmark datasets (TCGA, ICGC, CCLE, DepMap, MSigDB, cBioPortal).
4. Score each pathway:
   - confidence_score (0–1): how well-supported the mechanistic explanation is by existing literature.
   - novelty_score (0–1): how novel or understudied this specific pathway–cancer association is (0 = well-established textbook connection, 1 = no prior literature support)."""


# CSV schema for the summarized output
CSV_FIELDS = [
    "cancer_type", "pathway_id", "pathway_name", "q_value", "delta_means",
    "biological_relevance", "is_novel_hit", "novelty_score", "suggested_mechanism",
    "confidence_score", "model", "cache_hit"
]


# ------------------ Structured Output Schema ------------------

class PathwayInsight(BaseModel):
    pathway_id: str
    pathway_name: str
    biological_relevance: str
    is_novel_hit: bool
    novelty_score: float
    suggested_mechanism: str
    confidence_score: float


class AnalysisResults(BaseModel):
    insights: List[PathwayInsight]


# ------------------ CLI ------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Summarize PathwayAtlas Results with GPT-5")
    ap.add_argument("--q-threshold", type=float, default=0.05, help="Q-value threshold for inclusion")
    ap.add_argument("--out", default=os.path.join(RESULTS_P, "gpt_biological_insights.csv"), help="Output CSV path")
    ap.add_argument("--cache-dir", default=".cache_gpt_atlas", help="Cache directory")
    return ap.parse_args()


# ------------------ Gene Symbol Loading ------------------

def _fetch_kegg_gene_symbols(pathway_id: str) -> List[str]:
    """Fetch gene symbols for a pathway from the KEGG REST API."""
    try:
        r = http_requests.get(f"https://rest.kegg.jp/get/{pathway_id}", timeout=15)
        if r.status_code != 200:
            return []
        symbols = []
        in_gene = False
        for line in r.text.split('\n'):
            if line.startswith('GENE'):
                in_gene = True
                parts = line[12:].strip().split()
                if len(parts) >= 2:
                    symbols.append(parts[1].rstrip(';'))
            elif in_gene and line.startswith(' '):
                parts = line.strip().split()
                if len(parts) >= 2:
                    symbols.append(parts[1].rstrip(';'))
            elif in_gene:
                break
        return symbols
    except Exception:
        return []


def load_gene_symbols(pathway_ids: List[str], cache_dir: Path) -> Dict[str, List[str]]:
    """Return gene symbol lists per pathway, fetching missing ones from KEGG REST (cached)."""
    cache_path = cache_dir / "gene_symbols.json"
    cache: Dict[str, List[str]] = {}
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    missing = [pid for pid in pathway_ids if pid not in cache]
    if missing:
        print(f"  Fetching gene symbols for {len(missing)} pathways from KEGG…")
        for pid in missing:
            cache[pid] = _fetch_kegg_gene_symbols(pid)
            time.sleep(0.3)  # KEGG rate limit
        cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")

    return cache


# ------------------ Cache & IO Helpers ------------------

def ensure_cache_dir(cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)


def load_cache(cache_dir: Path, cancer_type: str) -> Optional[dict]:
    p = cache_dir / f"{cancer_type}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def save_cache(cache_dir: Path, cancer_type: str, data: dict):
    p = cache_dir / f"{cancer_type}.json"
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ------------------ GPT Interaction ------------------

def call_gpt_for_analysis(client: OpenAI, cancer_type: str, data_payload: str) -> dict:
    print(f"Requesting biological interpretation for {cancer_type}...")

    resp = client.responses.create(
        model=MODEL,
        tools=[{"type": "web_search_preview"}],
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Cancer Cohort: {cancer_type}\nTop Results Data:\n{data_payload}"}
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "AnalysisResults",
                "schema": AnalysisResults.model_json_schema(),
                "strict": True,
            }
        },
        temperature=0.2,
    )

    return json.loads(resp.output_text)


# ------------------ CSV Streaming ------------------

def append_and_sort_csv(path: Path, rows: List[Dict[str, Any]]):
    """Appends new rows, sorts the entire dataset by cancer_type, and overwrites the CSV."""
    if not rows:
        return

    new_df = pd.DataFrame(rows)
    new_df = new_df.reindex(columns=CSV_FIELDS)

    # Load existing data if the file exists and is not empty
    if path.exists() and path.stat().st_size > 0:
        try:
            existing_df = pd.read_csv(path, on_bad_lines='skip')
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        except pd.errors.EmptyDataError:
            combined_df = new_df
    else:
        combined_df = new_df

    # Remove duplicated lines
    combined_df = combined_df.drop_duplicates(subset=["cancer_type", "pathway_id", "is_novel_hit"], keep="last")

    # Drop rows with missing cancer_type (can appear if on_bad_lines='skip' drops partial rows)
    combined_df = combined_df.dropna(subset=["cancer_type"])

    # Sort by cancer type
    combined_df = combined_df.sort_values(by="cancer_type")

    # Move biological_relevance column to the end
    cols = combined_df.columns.tolist()
    cols.append(cols.pop(cols.index("biological_relevance")))
    combined_df = combined_df[cols]

    # QUOTE_ALL prevents future parse errors from commas inside text fields
    combined_df.to_csv(path, index=False, encoding='utf-8', quoting=csv.QUOTE_ALL)


# ------------------ Main Execution ------------------

def main():
    args = parse_args()

    if not API_KEY:
        print("OPENAI_API_KEY environment variable is required.")
        sys.exit(1)

    client = OpenAI(api_key=API_KEY)
    out_csv = Path(args.out)
    cache_dir = Path(args.cache_dir)
    ensure_cache_dir(cache_dir)

    # Find all result files in RESULTS_DISTANCES_P
    result_files = glob.glob(os.path.join(RESULTS_DISTANCES_P, "*.csv"))
    print(f"Found {len(result_files)} result files to process.")

    for file_path in sorted(result_files):
        cancer_type = Path(file_path).stem
        df = pd.read_csv(file_path, on_bad_lines='skip')
        df.columns = df.columns.str.strip()

        # Keep only KEGG human pathways
        df = df[df['pathway'].str.startswith('hsa')]

        # Filter for significant results: top 20 by delta_means
        sig_df = df[df['q_value'] <= args.q_threshold].sort_values('delta_means', ascending=False).head(20)

        if sig_df.empty:
            print(f"No significant results for {cancer_type}, skipping.")
            continue

        cached = load_cache(cache_dir, cancer_type)

        if cached:
            print(f"--- Cache hit for {cancer_type} [[]]")
            analysis = cached
            cache_hit = True
        else:
            # Enrich with gene symbols from KEGG
            pathway_ids = sig_df['pathway'].tolist()
            gene_symbols = load_gene_symbols(pathway_ids, cache_dir)

            # Build enriched data payload
            rows_for_gpt = []
            for _, row in sig_df.iterrows():
                syms = gene_symbols.get(row['pathway'], [])
                gene_str = ', '.join(syms[:40]) if syms else 'N/A'
                rows_for_gpt.append({
                    'pathway_id':        row['pathway'],
                    'pathway_name':      row['pathway_name'],
                    'q_value':           row['q_value'],
                    'delta_means':       row['delta_means'],
                    'num_mutations':     row['num_mutations'],
                    'num_genes':         row['num_genes'],
                    'num_covered_genes': row['num_covered_genes'],
                    'key_genes':         gene_str,
                })
            data_summary = pd.DataFrame(rows_for_gpt).to_string(index=False)

            try:
                analysis = call_gpt_for_analysis(client, cancer_type, data_summary)
                save_cache(cache_dir, cancer_type, analysis)
                cache_hit = False
                time.sleep(2)
            except Exception as e:
                print(f"Failed GPT analysis for {cancer_type}: {e}")
                continue

        # Map statistical data back to GPT's insights
        final_rows = []
        insights = analysis.get("insights", [])
        for item in insights:
            stats = sig_df[sig_df['pathway'] == item['pathway_id']]
            q_val  = stats['q_value'].values[0]   if not stats.empty else None
            d_mean = stats['delta_means'].values[0] if not stats.empty else None

            final_rows.append({
                "cancer_type":       cancer_type,
                "pathway_id":        item['pathway_id'],
                "pathway_name":      item['pathway_name'],
                "q_value":           q_val,
                "delta_means":       d_mean,
                "biological_relevance": item['biological_relevance'],
                "is_novel_hit":      item['is_novel_hit'],
                "novelty_score":     item.get('novelty_score'),
                "suggested_mechanism": item['suggested_mechanism'],
                "confidence_score":  item['confidence_score'],
                "model":             MODEL,
                "cache_hit":         cache_hit,
            })

        append_and_sort_csv(out_csv, final_rows)
        print(f"Successfully processed and appended insights for {cancer_type}.")

    print(f"Process complete. Biological insights saved to: {out_csv}")


if __name__ == "__main__":
    main()
