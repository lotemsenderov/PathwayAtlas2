#!/usr/bin/env Rscript
# Run dNdScv per cancer type on the preprocessed MC3 coding-SNV tables.
#
# Input : data/tcga_include_synonyms/per_cancer/{name}.csv
#           columns: sampleID, chr, pos, ref, mut, gene   (dNdScv uses first 5)
#           Names follow PathwayAtlas conventions (aml, hgsoc, ...) thanks to
#           preprocess_mc3.py.
# Output: results/dndscv/{name}.csv   (the gene-level sel_cv selection table)
#
# Usage:
#   Rscript run_dndscv.R              # run every per-cancer file
#   Rscript run_dndscv.R luad ucec    # run only the named cancers
#
# Reference: dNdScv ships RefCDS for GRCh37/hg19, which matches the MC3 build.

suppressWarnings(suppressMessages({
  library(data.table)
  library(dndscv)
}))

PER_CANCER_DIR <- file.path("data", "tcga_include_synonyms", "per_cancer")
OUT_DIR        <- file.path("results", "dndscv")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

args <- commandArgs(trailingOnly = TRUE)

if (!dir.exists(PER_CANCER_DIR)) {
  stop(sprintf("Per-cancer dir not found: %s\nRun preprocess_mc3.py first.", PER_CANCER_DIR))
}

all_files <- list.files(PER_CANCER_DIR, pattern = "\\.csv$", full.names = FALSE)
all_names <- sub("\\.csv$", "", all_files)

if (length(args) >= 1) {
  targets <- args
  missing <- setdiff(targets, all_names)
  if (length(missing) > 0)
    message(sprintf("Note: no input file for: %s", paste(missing, collapse = ", ")))
  targets <- intersect(targets, all_names)
} else {
  targets <- all_names
}

message(sprintf("Running dNdScv for %d cancer type(s).", length(targets)))

run_one <- function(name) {
  in_file  <- file.path(PER_CANCER_DIR, paste0(name, ".csv"))
  out_file <- file.path(OUT_DIR, paste0(name, ".csv"))

  muts <- fread(in_file, select = c("sampleID", "chr", "pos", "ref", "mut"),
                showProgress = FALSE)
  muts <- unique(muts)                 # drop exact duplicate calls
  if (nrow(muts) < 50) {
    message(sprintf("  %-14s skipped (only %d mutations)", name, nrow(muts)))
    return(invisible(NULL))
  }

  message(sprintf("  %-14s %d mutations …", name, nrow(muts)))
  res <- tryCatch(
    dndscv(as.data.frame(muts),
           max_muts_per_gene_per_sample = 3,
           max_coding_muts_per_sample = 3000),
           # default outp = 3 -> returns sel_cv (wmis_cv, pmis_cv, qmis_cv)
    error = function(e) {
      message(sprintf("    dndscv failed for %s: %s", name, conditionMessage(e)))
      NULL
    }
  )
  if (is.null(res)) return(invisible(NULL))

  fwrite(res$sel_cv, out_file)
  message(sprintf("    -> %s (%d genes)", out_file, nrow(res$sel_cv)))
}

for (nm in targets) run_one(nm)

message("All done.")
