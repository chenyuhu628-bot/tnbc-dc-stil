# Outcome-blind mapping of prepared count matrices. No pathology is loaded.
# Usage: Rscript run_mapping.R TASK_DIR [sample ...]
args <- commandArgs(trailingOnly=TRUE)
if (length(args)<1) stop('Supply task directory containing load_runtime.R and prepared/')
task <- normalizePath(args[1],winslash='/',mustWork=TRUE)
source(file.path(task,'load_runtime.R'))
suppressPackageStartupMessages(library(Seurat))
suppressPackageStartupMessages(library(Matrix))
options(future.globals.maxSize=8*1024^3)
if(requireNamespace('future',quietly=TRUE)) future::plan('sequential')
out <- file.path(task,'mapping'); dir.create(out,showWarnings=FALSE)
samples <- sort(list.dirs(file.path(task,'prepared'),full.names=FALSE,recursive=FALSE))
samples <- samples[grepl('^BC',samples)]
if(length(args)>1) samples <- intersect(samples,args[-1])
reference_dir <- Sys.getenv('CHA_REFERENCE_DIR',unset=file.path(task,'resources'))
for(sample in samples) {
  dest <- file.path(out,paste0(sample,'_labels.tsv.gz'))
  done <- file.path(out,paste0(sample,'_DONE'))
  if(file.exists(done) && file.exists(dest) && file.info(dest)$size>100 &&
     file.exists(file.path(out,paste0(sample,'mapped.rds'))) &&
     file.exists(file.path(out,paste0(sample,'_sessionInfo.txt')))) {
    message('Reusing completed label checkpoint: ',sample); next
  }
  message('START ',sample,' ',format(Sys.time(),tz='UTC',usetz=TRUE))
  input <- file.path(task,'prepared',sample)
  counts <- as(Matrix::readMM(file.path(input,'counts.mtx')),'CsparseMatrix')
  features <- read.delim(file.path(input,'features.tsv'),header=FALSE,stringsAsFactors=FALSE)
  bc <- readLines(file.path(input,'barcodes.tsv'),warn=FALSE)
  rownames(counts) <- make.unique(features[[2]])
  colnames(counts) <- bc
  stopifnot(length(bc)==ncol(counts),!anyDuplicated(bc),all(counts@x>=0))
  obj <- CreateSeuratObject(counts=counts,project=sample,min.cells=0,min.features=0)
  set.seed(20261201)
  obj <- RunAzimuth.Seurat(query=obj,reference=reference_dir,
                           annotation.levels=c('celltype.l1','celltype.l2','celltype.l3'),
                           do.adt=FALSE,verbose=TRUE,k.weight=50,n.trees=20,mapping.score.k=100)
  md <- obj[[]]; md$cell_id <- rownames(md); md$sample <- sample
  scores <- as.matrix(GetAssayData(obj[['prediction.score.celltype.l2']],slot='data'))
  # Seurat appends a 'max' score row in some versions; it is not a cell class.
  scores <- scores[!tolower(rownames(scores)) %in% c('max','prediction.score.max'),,drop=FALSE]
  for(j in seq_len(ncol(scores))) {
    ord <- order(scores[,j],decreasing=TRUE)
    md[colnames(scores)[j],'second_label_l2'] <- rownames(scores)[ord[2]]
    md[colnames(scores)[j],'second_score_l2'] <- scores[ord[2],j]
    md[colnames(scores)[j],'margin_l2'] <- scores[ord[1],j]-scores[ord[2],j]
  }
  con <- gzfile(dest,'wt'); write.table(md,con,sep='\t',quote=FALSE,row.names=FALSE); close(con)
  saveRDS(obj,file.path(out,paste0(sample,'mapped.rds')),compress=TRUE)
  write.table(as.data.frame(table(md$predicted.celltype.l2)),file.path(out,paste0(sample,'_counts.tsv')),
              sep='\t',quote=FALSE,row.names=FALSE)
  writeLines(capture.output(sessionInfo()),file.path(out,paste0(sample,'_sessionInfo.txt')))
  writeLines(paste('Completed',sample,'cells',nrow(md)),done)
  message('DONE ',sample,' ',ncol(obj),' cells ',format(Sys.time(),tz='UTC',usetz=TRUE))
  rm(obj,counts,md,scores); gc()
}
files <- sort(list.files(out,pattern='^BC.*_labels.tsv.gz$',full.names=TRUE))
all_labels <- do.call(rbind,lapply(files,function(f) read.delim(gzfile(f),check.names=FALSE,stringsAsFactors=FALSE)))
stopifnot(!anyDuplicated(all_labels$cell_id))
con <- gzfile(file.path(out,'cell_labels.tsv.gz'),'wt')
write.table(all_labels,con,sep='\t',quote=FALSE,row.names=FALSE); close(con)
writeLines(capture.output(sessionInfo()),file.path(out,'sessionInfo.txt'))
