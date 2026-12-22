#!/usr/bin/env Rscript
# MDD vs HC differences in every subfield-to-region connection (Supplementary Table 7, Figure 2a), ran on HPC
# Input:  data/clinical_all.csv (clinical variables, volumes and edges), data/included_subjects_mdd.csv
# Output: results/edge_level/
# 100,000 permutations of group labels; FDR across all 4,458 edges (p_fdr_global)

cat("Loading required libraries...\n")
suppressPackageStartupMessages({
  library(dplyr)
  library(future.apply)
})

# ------------------------------------------------------------------ settings
INPUT_CSV   <- "data/clinical_all.csv"
INCLUDED    <- "data/included_subjects_mdd.csv"   
N_PERM      <- 100000L
SEED        <- 123
OUT_DIR     <- "results/edge_level"
OUT_ALL     <- file.path(OUT_DIR, "edge_permutation_results.csv")
OUT_SIG     <- file.path(OUT_DIR, "significant_edges.csv")

# Each subfield's results are saved here as soon as it finishes, together with a progress log.
# If the job is stopped, rerunning the same command skips subfields that already finished.
# Delete this folder to start completely fresh.
PART_DIR    <- file.path(OUT_DIR, sprintf("edge_perm_parts_%dperm", N_PERM))
dir.create(PART_DIR, showWarnings = FALSE, recursive = TRUE)

COVARIATES <- c("age", "gender", "mirqc_fd_mean")
# Participant exclusions
EXCLUSIONS <- read.csv("data/participant_exclusions.csv", colClasses = "character")
RIGHT_HPC_EXCLUDE <- EXCLUSIONS$mdcid[EXCLUSIONS$scope == "right_hippocampus"]   # inadequate right hippocampal segmentation

subfield_names <- c(
  "CA1_left", "CA1_right", "CA2_left", "CA2_right",
  "CA3_left", "CA3_right", "CA4_left", "CA4_right",
  "DG_left", "DG_right", "subiculum_left", "subiculum_right"
)
right_subfields <- grep("_right$", subfield_names, value = TRUE)

# One math-library (BLAS/OpenMP) thread per worker. Set before the workers start so each
# inherits it; otherwise every worker can spawn one thread per core and oversubscribe the node.
Sys.setenv(OMP_NUM_THREADS = "1", OPENBLAS_NUM_THREADS = "1", MKL_NUM_THREADS = "1",
           VECLIB_MAXIMUM_THREADS = "1")

# Parallel processing: one worker per subfield, up to the allocated cores
# (override with the environment variable N_WORKERS, e.g. N_WORKERS=1 to run sequentially)
available_cores <- availableCores()
n_workers <- as.integer(Sys.getenv("N_WORKERS", min(available_cores, length(subfield_names))))
cat(sprintf("%s | BLAS: %s\n", R.version.string, La_library()))
cat(sprintf("Allocated %d CPU cores; running %d parallel workers...\n", available_cores, n_workers))
if (n_workers > 1) plan(multisession, workers = n_workers) else plan(sequential)

# ------------------------------------------------------------------ data
# Read only the columns this analysis needs: all non-edge columns plus the edges that involve a
# hippocampal subfield. data.table::fread is used because read.csv takes several minutes on a
# file with ~70,000 columns. Column names are cleaned exactly as read.csv would (make.names).
subfield_edge_pattern <- paste0("^(", paste(subfield_names, collapse = "|"), ")_TO_|_TO_(",
                                paste(subfield_names, collapse = "|"), ")$")
read_input <- function(path) {
  if (requireNamespace("data.table", quietly = TRUE)) {
    hdr <- names(data.table::fread(path, nrows = 0))
    hdr_clean <- make.names(hdr, unique = TRUE)
    keep <- !grepl("_TO_", hdr_clean) | grepl(subfield_edge_pattern, hdr_clean)
    d <- data.table::fread(path, select = hdr[keep], data.table = FALSE)
    names(d) <- hdr_clean[keep]
    cat(sprintf("Read %d of %d columns from %s\n", sum(keep), length(hdr), path))
  } else {
    cat("Package data.table not installed; using read.csv (slow for very wide files)\n")
    d <- read.csv(path)
  }
  d
}
t_read <- Sys.time()
merged <- read_input(INPUT_CSV)
cat(sprintf("Data loaded in %.1f s\n", as.numeric(difftime(Sys.time(), t_read, units = "secs"))))

# Keep the final sample (the same participants as every other analysis)
included <- read.csv(INCLUDED, colClasses = "character")
merged$mdcid <- as.character(merged$mdcid)
missing_ids <- setdiff(included$mdcid, merged$mdcid)
if (length(missing_ids) > 0) stop("Included participants missing from ", INPUT_CSV, ": ", paste(missing_ids, collapse = ", "))
merged <- merged[merged$mdcid %in% included$mdcid, ]

merged$clinical <- droplevels(relevel(factor(merged$clinical), ref = "HC"))
if (nlevels(merged$clinical) != 2) {
  stop("Expected exactly 2 levels in 'clinical' after subsetting; found: ",
       paste(levels(merged$clinical), collapse = ", "))
}
merged$group_mdd <- as.integer(merged$clinical != "HC")
merged$gender <- factor(merged$gender)   # categorical, matching C(gender) in the Python scripts

cat(sprintf("Participants: %d (MDD = %d, HC = %d)\n",
            nrow(merged), sum(merged$group_mdd == 1), sum(merged$group_mdd == 0)))

merged_right <- merged[!(merged$mdcid %in% RIGHT_HPC_EXCLUDE), ]

# ------------------------------------------------------------------ edge helpers
FC_cols <- grep("_TO_", names(merged), value = TRUE)

# As in the graph-metric scripts: a missing edge value stops the script
n_missing <- sum(is.na(merged[, FC_cols]))
if (n_missing > 0) stop(n_missing, " missing edge values among the subfield edges")

edge_nodes <- function(edge) strsplit(edge, "_TO_", fixed = TRUE)[[1]]

get_subfield_edges <- function(subfield) {
  FC_cols[grepl(paste0("^", subfield, "_TO_|_TO_", subfield, "$"), FC_cols)]
}

get_volume_terms <- function(edge, available_cols) {
  vol_terms <- paste0(edge_nodes(edge), "_stand_volume")
  vol_terms[vol_terms %in% available_cols]
}

# An edge needs the right-hemisphere exclusions if EITHER node is a right subfield
uses_right_subfield <- function(edge) any(edge_nodes(edge) %in% right_subfields)

build_rhs <- function(include_group, vol_terms) {
  terms <- c(if (include_group) "group_mdd", COVARIATES, if (length(vol_terms)) sprintf("`%s`", vol_terms))
  paste(terms, collapse = " + ")
}

# t statistic for group_mdd from a fitted lm (one response) or mlm (many responses).
# This is the same calculation summary.lm() performs (coefficient / SE from the fit's QR
# decomposition and residual variance), without building a full summary for every edge,
# which is ~25x faster. It is checked against summary() on the first permutation of every block.
group_t <- function(fit) {
  p1 <- seq_len(fit$rank)
  piv <- fit$qr$pivot[p1]
  cf <- as.matrix(coef(fit))
  j <- match("group_mdd", rownames(cf)[piv])
  R_inv <- chol2inv(fit$qr$qr[p1, p1, drop = FALSE])
  resid_var <- colSums(as.matrix(residuals(fit))^2) / fit$df.residual
  unname(cf["group_mdd", ] / sqrt(R_inv[j, j] * resid_var))
}

# Reference version using summary() directly (used for the check)
group_t_summary <- function(fit) {
  s <- summary(fit)
  if (inherits(s, "listof")) {
    unname(vapply(s, function(x) x$coefficients["group_mdd", "t value"], numeric(1)))
  } else {
    unname(s$coefficients["group_mdd", "t value"])
  }
}

# ------------------------------------------------------------------ core
# Fit observed lm() per edge and the permutation null for a set of edges that share
# the same data rows and the same covariates.
fit_edge_set <- function(subfield, edges, dat, vol_terms, use_right) {
  rhs <- build_rhs(TRUE, vol_terms)
  n <- nrow(dat)

  # ---- observed models: one lm() per edge
  obs <- do.call(rbind, lapply(edges, function(e) {
    fit <- lm(as.formula(paste0("`", e, "` ~ ", rhs)), data = dat)
    co <- summary(fit)$coefficients["group_mdd", ]
    ci <- confint(fit, "group_mdd", level = 0.95)
    tval <- unname(co["t value"])
    df_res <- fit$df.residual
    data.frame(
      subfield = subfield,
      edge = e,
      dataframe_used = if (use_right) "merged_right" else "merged",
      volume_covariates = paste(vol_terms, collapse = " + "),
      n_obs = nobs(fit),
      n_mdd = sum(dat$group_mdd == 1),
      n_hc = sum(dat$group_mdd == 0),
      beta = unname(co["Estimate"]),
      se = unname(co["Std. Error"]),
      t_stat = tval,
      df_resid = df_res,
      beta_ci_low = ci[1, 1],
      beta_ci_high = ci[1, 2],
      partial_r2 = tval^2 / (tval^2 + df_res),
      adj_r2 = summary(fit)$adj.r.squared,
      p_value = unname(co["Pr(>|t|)"]),
      stringsAsFactors = FALSE
    )
  }))

  # ---- permutation null: shuffle diagnostic-group labels (covariates held fixed) and refit
  # the same lm() model, with all edges in this set as responses at once
  Y <- as.matrix(dat[, edges, drop = FALSE])
  t_null <- matrix(NA_real_, nrow = N_PERM, ncol = length(edges))
  # Only the predictor columns: lm() otherwise scans every column of the data frame on each fit
  perm_dat <- dat[, c("group_mdd", COVARIATES, vol_terms), drop = FALSE]
  f_perm <- as.formula(paste("Y ~", rhs))
  progress_file <- file.path(PART_DIR, paste0(subfield, "_progress.log"))

  for (b in seq_len(N_PERM)) {
    perm_dat$group_mdd <- dat$group_mdd[sample.int(n)]
    fit_perm <- lm(f_perm, data = perm_dat)
    t_null[b, ] <- group_t(fit_perm)
    if (b == 1 && !isTRUE(all.equal(t_null[b, ], group_t_summary(fit_perm)))) {
      stop("group_t() does not match summary() t values for ", subfield, "; please report this.")
    }
    if (b == 1 || b %% 1000 == 0) {
      cat(sprintf("%s  block of %d edge(s): permutation %d / %d\n", format(Sys.time(), "%H:%M:%S"),
                  length(edges), b, N_PERM), file = progress_file, append = TRUE)
    }
  }

  obs$p_perm <- vapply(seq_along(edges), function(i) {
    t_perm <- t_null[, i]
    (sum(abs(t_perm) >= abs(obs$t_stat[i]), na.rm = TRUE) + 1) / (sum(!is.na(t_perm)) + 1)
  }, numeric(1))
  obs
}

# One block: edges that share the same participants and the same volume covariates
run_block <- function(subfield, edges, use_right, vol_terms, dat_left, dat_right) {
  dat <- if (use_right) dat_right else dat_left
  needed <- c("group_mdd", COVARIATES, vol_terms)
  dat <- dat[complete.cases(dat[, needed, drop = FALSE]), , drop = FALSE]
  fit_edge_set(subfield, edges, dat, vol_terms, use_right)
}

run_subfield_permutation <- function(subfield, dat_left, dat_right) {
  part_file <- file.path(PART_DIR, paste0(subfield, ".csv"))
  if (file.exists(part_file)) {
    cat(sprintf("  %s: already finished, loading %s\n", subfield, part_file))
    return(read.csv(part_file, stringsAsFactors = FALSE))
  }

  t_start <- Sys.time()
  edges <- get_subfield_edges(subfield)
  if (length(edges) == 0) return(NULL)

  info <- data.frame(edge = edges, stringsAsFactors = FALSE)
  info$use_right <- grepl("_right$", subfield) | vapply(edges, uses_right_subfield, logical(1))
  info$vol_key <- vapply(edges, function(e) paste(get_volume_terms(e, names(dat_left)), collapse = "|"), "")

  # Edges sharing the same data (left/right exclusions) and the same volume covariates are
  # permuted together
  blocks <- split(info, list(info$use_right, info$vol_key), drop = TRUE)
  res <- do.call(rbind, lapply(blocks, function(b) {
    vol_terms <- if (nzchar(b$vol_key[1])) strsplit(b$vol_key[1], "|", fixed = TRUE)[[1]] else character(0)
    run_block(subfield, b$edge, b$use_right[1], vol_terms, dat_left, dat_right)
  }))
  res <- res[match(edges, res$edge), ]          # restore original edge order
  rownames(res) <- NULL

  write.csv(res, part_file, row.names = FALSE)
  cat(sprintf("  %s: %d edges, %d blocks, %.1f min (saved %s)\n", subfield, length(edges), length(blocks),
              as.numeric(difftime(Sys.time(), t_start, units = "mins")), part_file))
  res
}

# Give each worker only the columns its subfield needs (keeps memory and start-up time low)
make_slice <- function(dat, subfield) {
  edges <- get_subfield_edges(subfield)
  vols <- unique(unlist(lapply(edges, get_volume_terms, available_cols = names(dat))))
  dat[, unique(c("mdcid", "group_mdd", COVARIATES, vols, edges)), drop = FALSE]
}

# ------------------------------------------------------------------ run
cat(sprintf("Running %d group-label permutations across %d subfields...\n",
            N_PERM, length(subfield_names)))
cat(sprintf("Progress logs and per-subfield results: %s/\n", PART_DIR))
tasks <- lapply(subfield_names, function(sf) {
  list(subfield = sf, left = make_slice(merged, sf), right = make_slice(merged_right, sf))
})
set.seed(SEED)
all_subfield_dfs <- future_lapply(tasks, function(tk) {
  run_subfield_permutation(tk$subfield, tk$left, tk$right)
}, future.seed = TRUE)
final_results <- do.call(rbind, all_subfield_dfs)

# Connected ROI and edge type
final_results$connected_roi <- vapply(final_results$edge, function(e) {
  x <- edge_nodes(e)
  if (x[1] %in% subfield_names) x[2] else x[1]
}, "")
final_results$edge_type <- ifelse(
  vapply(final_results$edge, function(e) all(edge_nodes(e) %in% subfield_names), logical(1)),
  "subfield-subfield", "subfield-roi"
)

# Subfield-subfield edges appear in both subfields' families; count each edge once for global FDR
final_results$edge_key <- vapply(final_results$edge, function(e) paste(sort(edge_nodes(e)), collapse = "__"), "")
uniq <- final_results[!duplicated(final_results$edge_key), c("edge_key", "p_perm")]
uniq$p_fdr_global <- p.adjust(uniq$p_perm, method = "fdr")
final_results$p_fdr_global <- uniq$p_fdr_global[match(final_results$edge_key, uniq$edge_key)]

col_order <- c(
  "subfield", "edge", "connected_roi", "edge_type", "dataframe_used", "volume_covariates",
  "n_obs", "n_mdd", "n_hc",
  "beta", "se", "t_stat", "df_resid", "beta_ci_low", "beta_ci_high",
  "partial_r2", "adj_r2",
  "p_value", "p_perm", "p_fdr_global"
)
final_results <- final_results[, col_order]

write.csv(final_results, OUT_ALL, row.names = FALSE)
# Significant edges as reported in the paper: FDR across all unique edges
sig_edges <- final_results %>% filter(p_fdr_global <= 0.05)
write.csv(sig_edges, OUT_SIG, row.names = FALSE)

cat(sprintf("Finished. %d edge tests (%d unique edges); %d significant after FDR across all unique edges.\n",
            nrow(final_results), nrow(uniq), sum(uniq$p_fdr_global <= 0.05)))
