#!/usr/bin/env Rscript

scratch <- Sys.getenv("ARTEMIS_M5_SCRATCH")
stopifnot(nchar(scratch) > 0)
suppressPackageStartupMessages({
  library(Matrix)
  library(Seurat)
})

path <- function(name) file.path(scratch, name)
cells <- read.delim(path("cells.tsv"), stringsAsFactors = FALSE)
features <- read.delim(path("features.tsv"), stringsAsFactors = FALSE, quote = "")
markers <- read.delim(path("modules.tsv"), stringsAsFactors = FALSE)
counts <- as(readMM(gzfile(path("tumor_counts.mtx.gz"))), "CsparseMatrix")
stopifnot(nrow(cells) == 12805, length(unique(cells$donor_id)) == 32)
stopifnot(nrow(counts) == nrow(features), ncol(counts) == nrow(cells))
rownames(counts) <- features$feature_id
colnames(counts) <- paste0("r", cells$source_row_index)

groups <- split(markers$gene, factor(markers$module, levels = paste0("M", 1:13)))
db <- lapply(groups, function(genes) {
  ids <- features$feature_id[match(genes, features$feature_name)]
  for (gene in genes[!is.na(ids)]) {
    stopifnot(sum(features$feature_name == gene, na.rm = TRUE) == 1L)
  }
  unname(ids[!is.na(ids)])
})
stopifnot(length(db) == 13L, all(lengths(db) > 0), length(db[["M5"]]) == 11L)
object <- CreateSeuratObject(counts = counts, min.cells = 0, min.features = 0)
stopifnot(identical(rownames(object), rownames(counts)), identical(colnames(object), colnames(counts)))
object <- NormalizeData(object, normalization.method = "LogNormalize",
                        scale.factor = 100000, verbose = FALSE)
object <- AddModuleScore(object, features = db, nbin = 24, ctrl = 100,
                         seed = 1, name = "public_program_", assay = "RNA")
score <- object[[]][["public_program_5"]]
stopifnot(length(score) == nrow(cells), all(is.finite(score)))

patient <- aggregate(score, by = list(donor_id = cells$donor_id), FUN = mean)
colnames(patient)[2] <- "M5_AddModuleScore"
patient$Tumor <- unname(table(cells$donor_id)[patient$donor_id])
write.table(patient, path("M5_AddModuleScore_patient.tsv"), quote = FALSE,
            row.names = FALSE, sep = "\t")
write.table(data.frame(cells, M5_AddModuleScore = score),
            path("M5_AddModuleScore_cell.tsv"), quote = FALSE, row.names = FALSE, sep = "\t")
write.table(data.frame(module = names(groups), supplied = lengths(groups), matched = lengths(db)),
            path("public_marker_match.tsv"), quote = FALSE, row.names = FALSE, sep = "\t")
writeLines(capture.output(sessionInfo()), path("Seurat_session.txt"))
