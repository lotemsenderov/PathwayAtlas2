#!/usr/bin/env python3
"""Inventory PathwayAtlas2 evidence and create a modular LaTeX thesis draft."""
import argparse, csv, hashlib, shutil
from pathlib import Path
TAB={".csv",".tsv",".xlsx",".xls",".json",".pickle",".pkl"}
IMG={".png",".jpg",".jpeg",".pdf"}
EXT=TAB|IMG|{".txt",".md"}

def esc(s):
    for a,b in [("_",r"\_"),("&",r"\&"),("%",r"\%"),("#",r"\#")]: s=str(s).replace(a,b)
    return s

def profile(p):
    if p.suffix.lower() not in {".csv",".tsv"}: return "","",""
    if p.stat().st_size > 20 * 1024 * 1024: return "not counted", "", "Large table; inspect selectively"
    try:
        with p.open(encoding="utf-8-sig",errors="replace",newline="") as f:
            r=csv.reader(f,delimiter="\t" if p.suffix.lower()==".tsv" else ","); h=next(r,[]); n=sum(1 for _ in r)
        return n,len(h),", ".join(h[:12])
    except Exception as e: return "","",f"Unreadable: {e}"

def put(p,s,overwrite):
    if overwrite or not p.exists(): p.write_text(s.rstrip()+"\n",encoding="utf-8")

def run(a):
    repo=a.repo_root.resolve(); out=(repo/a.output).resolve() if not a.output.is_absolute() else a.output.resolve()
    sec=out/"sections"; figdir=out/"figures"; sec.mkdir(parents=True,exist_ok=True); figdir.mkdir(exist_ok=True)
    roots=[("data",a.data_dir or repo/"data"),("results",a.results_dir or repo/"results"),("figures",a.figures_dir or repo/"figures"),("plots",repo/"plots")]
    found=[]; seen=set()
    for category,root in roots:
        root=Path(root)
        if root.exists():
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix.lower() in EXT and p not in seen:
                    seen.add(p); found.append((category,p))
    rows=[]; figs=[]
    for category,p in found:
        nr,nc,cols=profile(p)
        try: shown=p.relative_to(repo)
        except ValueError: shown=p
        rows.append(dict(category=category,path=str(shown),extension=p.suffix.lower(),bytes=p.stat().st_size,rows=nr,columns_count=nc,columns=cols))
        if p.suffix.lower() in IMG and len(figs) < a.max_figures:
            name=f"{p.stem}_{hashlib.sha1(str(p).encode()).hexdigest()[:8]}{p.suffix.lower()}"
            shutil.copy2(p,figdir/name); figs.append((p.name,name))
    fields=["category","path","extension","bytes","rows","columns_count","columns"]
    with (out/"evidence_inventory.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    main=r"""\documentclass[12pt,a4paper]{report}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx}\usepackage{hyperref}
\title{Identifying Cancer-Specific Pathogenic Pathways with Protein Language Models}
\author{TODO: Author name}\date{\today}
\begin{document}\maketitle
\begin{abstract}TODO: Complete after verifying all results.\end{abstract}
\tableofcontents
\input{sections/introduction}\input{sections/motivation}
\input{sections/research_question}\input{sections/methods}
\input{sections/results}\input{sections/discussion}
% Uncomment after adding verified citations:
% \bibliographystyle{plain}
% \bibliography{references}
\end{document}"""
    chapters={
"introduction.tex":r"""\chapter{Introduction}
Protein-coding variants can alter protein function and contribute to oncogenesis. Protein language models estimate whether substitutions are compatible with patterns learned from natural proteins. This thesis tests whether ESM-1b scores reveal cancer-specific effects at pathway level by comparing patient variants with a background model.
% TODO: Add verified citations for ESM-1b, KEGG, TCGA/cBioPortal, ClinVar, and pathway analysis.""",
"motivation.tex":r"""\chapter{Motivation}
Cancer genomes contain many passenger mutations, and gene-level recurrence can miss distributed effects across members of one pathway. Aggregating protein-level variant scores by pathway may capture coordinated signals while retaining biological interpretation and prioritizing candidates for validation.""",
"research_question.tex":r"""\chapter{Research Question}
\textbf{Primary question:} Can ESM-1b-derived variant-effect scores distinguish pathways containing cancer-specific pathogenic mutations from patterns expected under a background mutation model?
% TODO: State hypotheses, primary distance, significance threshold, and correction procedure exactly as implemented.""",
"methods.tex":r"""\chapter{Methods}
\section{Overview}
The pipeline obtains cancer variants and clinical metadata, maps variants to protein sequences and KEGG pathways, constructs a background SNV model, and scores substitutions with ESM-1b. It compares cancer and background pathway distributions using a distance statistic, bootstrap inference, and false-discovery-rate correction.
\section{Variant-effect scoring}
ESM-1b sequence log probabilities quantify substitution compatibility, with ClinVar-labelled variants supporting calibration or validation.
% TODO: Extract cohort rules, formula and direction, sequence windows, distance definition, bootstrap count, randomization unit, versions, and FDR method from code.""",
"discussion.tex":r"""\chapter{Discussion}
The framework connects protein-sequence plausibility with pathway-level cancer analysis. Interpretation must consider model uncertainty, pathway annotation, cohort mutation burden, protein length, pathway overlap, and dependent tests. Enrichment does not establish causal pathogenicity or clinical utility.
% TODO: Discuss verified findings, known biology, negative results, sensitivity analyses, validation, limitations, and future work."""
}
    result=[r"\chapter{Results}",f"The inventory contains {sum(x['extension'] in TAB for x in rows)} tabular or serialized files and {len(figs)} figures.",r"% TODO: Report verified cohorts, pathways, effects, p-values, and FDR-adjusted q-values."]
    for i,(original,name) in enumerate(figs[:12],1):
        result += [r"\begin{figure}[htbp]\centering",rf"\includegraphics[width=.88\textwidth]{{figures/{esc(name)}}}",rf"\caption{{TODO: Interpret {esc(original)} from its data and plotting script.}}",rf"\label{{fig:auto-{i}}}\end{{figure}}"]
    chapters["results.tex"]="\n".join(result)
    put(out/"main.tex",main,a.overwrite)
    for n,s in chapters.items(): put(sec/n,s,a.overwrite)
    put(out/"references.bib","% Add verified BibTeX records here.",a.overwrite)
    print(f"Wrote {out}; inventoried {len(rows)} files and copied {len(figs)} figures.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo-root",type=Path,default=Path.cwd()); p.add_argument("--output",type=Path,default=Path("thesis"))
    p.add_argument("--max-figures",type=int,default=100); p.add_argument("--data-dir",type=Path); p.add_argument("--results-dir",type=Path); p.add_argument("--figures-dir",type=Path); p.add_argument("--overwrite",action="store_true")
    run(p.parse_args())
