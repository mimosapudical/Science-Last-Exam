# Reuse one pinned Seurat read; outcome extraction remains gated by prediction freeze.
suppressPackageStartupMessages(library(SeuratObject))
suppressPackageStartupMessages(library(Matrix))
args <- commandArgs(trailingOnly=TRUE)
# The ordering is testable without loading a real patient dataset.
orchestrate <- function(stage_fn, python_fn, hash_fn, check_fn) {
  stage_fn("schema")
  python_fn("reference")
  stage_fn("mapping")
  python_fn("freeze")
  python_fn("prepare")
  hash_fn()
  stage_fn("outcome")
  check_fn()
}
if(length(args)==1L && args[1]=="smoke"){
  events <- character()
  record <- function(z) {events <<- c(events,z); invisible(NULL)}
  orchestrate(record,record,function()record("hash"),function()record("check"))
  stopifnot(identical(events,c("schema","reference","mapping","freeze","prepare","hash","outcome","check")))
  events <- character()
  failed <- try(orchestrate(record,function(z){record(z); if(z=="prepare")stop("injected failure")},
                           function()record("hash"),function()record("check")),silent=TRUE)
  stopifnot(inherits(failed,"try-error"), !any(events %in% c("hash","outcome","check")))
  cat("Single-read orchestration and fail-closed freeze ordering: PASS\n")
  quit(save="no",status=0L)
}
stopifnot(length(args)==3L || (length(args)==4L && args[1]=="all"))
stage <- args[1]; work <- normalizePath(args[3],mustWork=TRUE)
x <- readRDS(args[2]); m <- x@meta.data; a <- x@assays[["RNA"]]@counts
# Drop other Seurat assays, scaled data and reductions before running Python.
rm(x); invisible(gc(full=TRUE))
stopifnot(nrow(m)==192203L, nrow(a)==36601L, identical(colnames(a),rownames(m)), !anyDuplicated(rownames(a)))
lib <- as.character(m[["Library"]]); dx <- as.character(m[["Diabetes Status"]])
stopifnot(all(grepl("^HPAP-[0-9]{3}$",lib)),length(unique(lib))==65L)
stopifnot(all(vapply(split(dx,lib),function(z)length(unique(z))==1L,logical(1))))
# Author HPAP-SoupX.R derives Library from first 8 barcode characters and defines these disease IDs.
stopifnot(all(substr(rownames(m),1,8)==lib))
t2d <- sprintf("HPAP-%03d",c(51,57,58,61,65,70,79,81,83,85,88,90,91,100,106,108,109))
stopifnot(setequal(unique(lib[dx=="T2D"]),t2d))
keep <- m[["Cell Type Grouped"]]=="Beta" & dx %in% c("ND","T2D")
stopifnot(sum(keep)==25015L, length(unique(lib[keep & dx=="ND"]))==27L,length(unique(lib[keep & dx=="T2D"]))==17L)
run_stage <- function(stage){
if(stage=="schema"){
  writeLines(rownames(a),file.path(work,"external_features.txt"))
  cat("Donor ID format, barcode prefix and published T2D ID roster: PASS. No IDs or counts printed.\n")
} else if(stage=="mapping"){
  features <- readLines(file.path(work,"mapping_features.txt"))
  stopifnot(length(features)>=1592L, !anyDuplicated(features),all(features %in% rownames(a)))
  ix <- match(features,rownames(a)); v <- a[ix,which(keep),drop=FALSE]
  stopifnot(all(is.finite(v@x)),all(v@x>=0),all(v@x==round(v@x)))
  writeMM(v,file.path(work,"mapping.mtx"))
  writeLines(rownames(v),file.path(work,"mapping_features_actual.txt"))
  # Keep pseudonymous donor indices inside the ephemeral runner only.
  meta <- data.frame(donor=match(lib[keep],sort(unique(lib[keep]))),diagnosis=dx[keep])
  write.table(meta,file.path(work,"mapping_meta.tsv"),sep="\t",quote=FALSE,row.names=FALSE)
  writeLines(rownames(m)[keep],file.path(work,"mapping_cell_order.txt"))
  cat("Mapping-only matrix exported inside temporary workspace. No outcome-gene values exported.\n")
} else if(stage=="outcome"){
  stopifnot(file.exists(file.path(work,"freeze.json")),
            file.exists(file.path(work,"frozen_predictions.npz")),
            file.exists(file.path(work,"frozen_external_partition.npz")))
  stopifnot(identical(readLines(file.path(work,"mapping_cell_order.txt")),rownames(m)[keep]))
  features <- readLines(file.path(work,"outcome_features.txt"))
  mapping <- readLines(file.path(work,"mapping_features.txt"))
  stopifnot(length(features)==17633L,!anyDuplicated(features),all(features %in% rownames(a)),length(intersect(mapping,features))==0L)
  v <- a[match(features,rownames(a)),which(keep),drop=FALSE]
  stopifnot(inherits(v,"dgCMatrix"),all(is.finite(v@x)),all(v@x>=0),all(v@x==round(v@x)))
  writeBin(v@p,file.path(work,"B_p.bin"),size=4,endian="little")
  writeBin(v@i,file.path(work,"B_i.bin"),size=4,endian="little")
  writeBin(v@x,file.path(work,"B_x.bin"),size=8,endian="little")
  writeLines(rownames(v),file.path(work,"outcome_features_actual.txt"))
  writeLines(colnames(v),file.path(work,"outcome_cell_order.txt"))
  cat("Outcome panel extracted only into temporary runner workspace.\n")
} else stop("unknown stage")
  invisible(NULL)
}
if(stage=="all"){
  source <- normalizePath(args[4],mustWork=TRUE)
  run_checked <- function(command,argv,stdout=""){
    status <- system2(command,shQuote(argv),stdout=stdout)
    if(!identical(as.integer(status),0L))stop("subprocess failed: ",command," (",status,")")
  }
  python_stage <- function(z){
    if(z=="reference")run_checked("python",c("scripts/common_panel_r10b.py","reference","--source",source,"--work",work))
    else if(z %in% c("freeze","prepare")){
      argv <- c("scripts/fixed_cohort_r10c.py",z,"--work",work)
      if(z=="freeze")argv <- c(argv,"--source",source)
      run_checked("python",argv)
    } else stop("unknown Python stage")
  }
  files <- file.path(work,c("freeze.json","frozen_predictions.npz","frozen_external_partition.npz"))
  hashfile <- file.path(work,"frozen.sha256")
  orchestrate(run_stage,python_stage,
              function(){run_checked("sha256sum",files,stdout=hashfile);cat(readLines(hashfile),sep="\n")},
              function()run_checked("sha256sum",c("--check",hashfile)))
  cat("Single-read extraction complete; frozen inputs verified.\n")
} else run_stage(stage)
