---
name: write-pathway-atlas-thesis
description: Inspect PathwayAtlas2 source code, data, results, and figures and create or revise an evidence-grounded modular LaTeX thesis about using ESM-1b variant-effect scores to identify cancer-specific pathogenic pathways. Use for thesis drafting, result synthesis, methods reconstruction, figure selection, LaTeX generation, or consistency checks in this repository.
---

# Write the PathwayAtlas Thesis

## Workflow

1. Read `AGENTS.md`, `references/project-context.md`, `definitions.py`, and relevant stage scripts.
2. Locate evidence in `data/`, `results/`, `plots/`, and `figures/`. Treat filenames as navigation aids, not evidence.
3. Run `scripts/generate_thesis.py` from the repository root.
4. Replace `TODO` markers only with claims supported by code, tables, plots, or user context.
5. Keep `introduction.tex`, `motivation.tex`, `methods.tex`, `research_question.tex`, `results.tex`, and `discussion.tex` separate.
6. Identify the result file, columns, and script supporting each quantitative claim.
7. Compile with `latexmk -pdf main.tex` from `thesis/` when available.

## Evidence Rules

- Never infer significance from appearance or fabricate results, thresholds, citations, or interpretations.
- Distinguish results from hypotheses and literature context.
- Verify score direction and distance definitions in code.
- Flag absent inputs and ambiguous columns as `TODO`.
- Treat generated prose as a draft requiring author and supervisor review.

## Generator

```bash
python3 .codex/skills/write-pathway-atlas-thesis/scripts/generate_thesis.py --repo-root . --output thesis
```

Pass `--data-dir`, `--results-dir`, or `--figures-dir` for external outputs. `--overwrite` intentionally regenerates drafts; the default preserves them.
