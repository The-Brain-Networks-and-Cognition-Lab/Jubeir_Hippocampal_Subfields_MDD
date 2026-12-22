# Group differences in subfield structure (Supplementary Tables 2 and 3), and
# graph metric results adjusted for subfield structure (Supplementary Table 11)
# Input:  results/graph_metrics/, data/clinical_all.csv, data/structural_subject_values.csv, data/included_subjects_mdd.csv
# Output: results/structure/
# Structure tests: 10,000 permutations of group labels; FDR across subfields within each measure

library(dplyr)
library(tidyr)
library(purrr)
library(stringr)

# ------------------------------------------------------------
# 1. SETTINGS 
# ------------------------------------------------------------
paths <- list(
  metrics  = "results/graph_metrics/zero_negative/hippocampal_subfield_node_metrics_long.csv",
  clinical = "data/clinical_all.csv",
  struct   = "data/structural_subject_values.csv"
)
out_dir <- "results/structure"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

group_var <- "clinical"
group_ref <- "HC"       # reference level, so beta = patients minus HC
set.seed(2026)

# ---- (A) Structural group differences ----
# Subfields to test, in table order (names as in the structural file)
struct_subfields <- c("CA1_left", "CA1_right", "CA2_left", "CA2_right",
                      "CA3_left", "CA3_right", "CA4_left", "CA4_right",
                      "DG_left",  "DG_right",  "subiculum_left", "subiculum_right")

# One FDR family per measure. "{roi}" is replaced by each subfield.
# column    = column for subiculum and CA1-CA4
# dg_column = column for DG (NA = not available for DG)
# Morphometry (hipp_* / dentate_*) comes from the structural file; volume and
# covariates from the clinical file.
struct_measures <- list(
  Volume       = list(column    = "{roi}_volume",
                      dg_column = "{roi}_volume",
                      covs      = c("age", "gender", "EstimatedTotalIntraCranialVol")),
  Thickness    = list(column    = "hipp_thickness_{roi}",
                      dg_column = NA_character_,
                      covs      = c("age", "gender")),
  Gyrification = list(column    = "hipp_gyrification_{roi}",
                      dg_column = "dentate_gyrification_{roi}",
                      covs      = c("age", "gender")),
  Curvature    = list(column    = "hipp_curvature_{roi}",
                      dg_column = "dentate_curvature_{roi}",
                      covs      = c("age", "gender"))
)
n_perm_struct <- 10000     # FDR is applied to the permutation p values

# ---- (B) FC sensitivity analysis ----
# Significant FC measures from the main analysis (drop any that weren't significant)
outcomes <- tribble(
  ~label,           ~metric,                  ~roi,
  "CA1 strength",   "strength",               "CA1_left",
  "CA1 clustering", "clustering_coefficient", "CA1_left",
  "CA1 closeness",  "closeness_centrality",   "CA1_left",
  "CA2 clustering", "clustering_coefficient", "CA2_left",
  "CA4 betweenness", "betweenness_centrality", "CA4_left"
)

# Covariates in every model; each measure gets the volume/morphometry of its own subfield
base_covs <- c("{roi}_stand_volume", "mirqc_fd_mean", "gender", "age")

# Morphometry added on top of base_covs, one model per entry
morph_sets <- list(
  "Base"              = character(0),
  "+ Thickness"       = "hipp_thickness_{roi}",
  "+ Gyrification"    = "hipp_gyrification_{roi}",
  "+ Curvature"       = "hipp_curvature_{roi}"
)

fill_roi <- function(x, roi) gsub("{roi}", roi, x, fixed = TRUE)

# ------------------------------------------------------------
# 2. LOAD AND MERGE DATA (one row per subject)
# ------------------------------------------------------------
prep_groups <- function(d) {
  d %>% mutate(across(any_of("gender"), factor),
               !!group_var := relevel(factor(.data[[group_var]]), ref = group_ref))
}

all_covs    <- unique(unlist(map(unique(outcomes$roi), ~ fill_roi(c(base_covs, unlist(morph_sets)), .x))))
struct_vars <- grep("^hipp_", all_covs, value = TRUE)
clin_vars   <- setdiff(all_covs, struct_vars)

# FC metrics: long -> wide, columns named "<metric>__<roi>"
fc <- read.csv(paths$metrics) %>%
  filter(roi %in% unique(outcomes$roi)) %>%
  dplyr::select(subject_id, roi, all_of(unique(outcomes$metric))) %>%
  pivot_wider(names_from = roi, values_from = all_of(unique(outcomes$metric)),
              names_glue = "{.value}__{roi}")

clin_raw <- read.csv(paths$clinical) %>% rename(subject_id = mdcid)
clin     <- clin_raw %>% dplyr::select(subject_id, all_of(c(group_var, clin_vars)))

struct_raw <- read.csv(paths$struct) %>%
  mutate(subject_id = as.numeric(str_extract(sub, "(?<=proj)\\d+")))
struct <- struct_raw %>% dplyr::select(subject_id, all_of(struct_vars))

included <- read.csv("data/included_subjects_mdd.csv", colClasses = "character")$mdcid   # final sample: 25 MDD, 30 HC

for (nm in c("fc", "clin", "struct")) {
  dups <- sum(duplicated(get(nm)$subject_id))
  if (dups > 0) stop(nm, " has ", dups, " duplicated subject_id rows")
}

# Flag subjects whose group/age/sex differ between the clinical and structural files
shared <- intersect(c(group_var, "age", "gender"), names(struct_raw))
if (length(shared) > 0) {
  chk <- inner_join(clin_raw[, c("subject_id", shared)], struct_raw[, c("subject_id", shared)],
                    by = "subject_id", suffix = c("", ".struct"))
  for (v in shared) {
    n_diff <- sum(as.character(chk[[v]]) != as.character(chk[[paste0(v, ".struct")]]), na.rm = TRUE)
    if (n_diff > 0) message("Note: '", v, "' differs between clinical and structural files for ",
                            n_diff, " subjects (different coding, or values really disagree).")
  }
}

dat <- fc %>%
  inner_join(clin,   by = "subject_id") %>%
  inner_join(struct, by = "subject_id") %>%
  prep_groups()

missing_ids <- setdiff(included, as.character(dat$subject_id))
if (length(missing_ids) > 0) stop("Included participants without FC, clinical or structural data: ",
                                  paste(missing_ids, collapse = ", "))
cat("Subjects with FC + clinical + structural data:", nrow(dat), "\n")
print(table(dat[[group_var]]))

# ------------------------------------------------------------
# 3. MODEL FOR THE GROUP TERM (optional permutation test)
# ------------------------------------------------------------
# Partial R2 for group = (RSS without group - RSS with group) / RSS without group.
# Permutation, p_perm = (1 + #{|t_perm| >= |t_obs|}) / (n_perm + 1):
# where each permutation shuffles the group labels across participants, keeps the outcome and
# covariates fixed, and refits the model.
# By Frisch-Waugh, this only needs the outcome and group residualized on the
# covariates, so all permutations run as one matrix step.
fit_group_effect <- function(d, y, covs, n_perm = 0) {
  fit    <- lm(reformulate(c(group_var, covs), response = y), data = d)
  X      <- model.matrix(fit)
  g_cols <- attr(X, "assign") == match(group_var, attr(terms(fit), "term.labels"))
  yv     <- model.response(model.frame(fit))
  qr_r   <- qr(X[, !g_cols, drop = FALSE])
  q      <- sum(g_cols)
  df     <- fit$df.residual
  
  group_F <- function(Y) {
    rss_f <- colSums(qr.resid(fit$qr, Y)^2)
    rss_r <- colSums(qr.resid(qr_r, Y)^2)
    list(F = ((rss_r - rss_f) / q) / (rss_f / df), pr2 = (rss_r - rss_f) / rss_r)
  }
  obs <- group_F(as.matrix(yv))
  
  p_perm <- NA_real_
  if (n_perm > 0) {
    if (q != 1) stop("Permutation test expects a two-level group variable")
    n_obs  <- length(yv)
    idx    <- replicate(n_perm, sample.int(n_obs))     # one column per permutation
    g      <- X[, g_cols]
    e_y    <- qr.resid(qr_r, yv)                       # outcome residualized on covariates
    
    E <- matrix(e_y, n_obs, n_perm)
    G <- qr.resid(qr_r, matrix(g[idx], nrow = n_obs))  # shuffled labels residualized on covariates
    
    ss_g   <- colSums(G * E)^2 / colSums(G^2)          # RSS drop from adding group
    F_perm <- ss_g / ((colSums(E^2) - ss_g) / df)      # = t_perm^2
    p_perm <- (1 + sum(F_perm >= obs$F * (1 - 1e-10))) / (n_perm + 1)
  }
  
  terms_g <- colnames(X)[g_cols]
  co      <- summary(fit)$coefficients[terms_g, , drop = FALSE]
  ci      <- confint(fit)[terms_g, , drop = FALSE]
  
  tibble(
    term       = terms_g,
    n          = length(yv),
    df         = df,
    beta       = co[, "Estimate"],
    se         = co[, "Std. Error"],
    t          = co[, "t value"],
    ci_low     = ci[, 1],
    ci_high    = ci[, 2],
    partial_r2 = obs$pr2,
    adj_r2     = summary(fit)$adj.r.squared,
    p_raw      = co[, "Pr(>|t|)"],
    p_perm     = p_perm
  )
}

# ------------------------------------------------------------
# 4. (A) GROUP DIFFERENCES IN SUBFIELD STRUCTURE
# ------------------------------------------------------------

# Exact column name if present, otherwise a case-insensitive match, otherwise NA
find_col <- function(wanted, cols) {
  if (wanted %in% cols) return(wanted)
  hit <- cols[tolower(cols) == tolower(wanted)]
  if (length(hit) > 0) hit[1] else NA_character_
}

# One row per measure x subfield. DG uses dg_column; DG thickness (NA) is dropped.
tests <- imap_dfr(struct_measures, function(m, name) tibble(
  measure  = name,
  subfield = struct_subfields,
  template = if_else(str_detect(struct_subfields, "^DG_"), m$dg_column, m$column),
  covs     = list(m$covs)
)) %>%
  filter(!is.na(template)) %>%
  mutate(
    src      = if_else(str_detect(template, "^(hipp|dentate)_"), "struct", "clin"),
    y_wanted = map2_chr(template, subfield, fill_roi),
    y        = map2_chr(y_wanted, src, ~ find_col(.x, if (.y == "struct") names(struct_raw) else names(clin_raw)))
  )

if (any(is.na(tests$y))) stop("Columns not found: ", paste(tests$y_wanted[is.na(tests$y)], collapse = ", "))

cat("\nColumns used for each structural test:\n")
print(as.data.frame(dplyr::select(tests, measure, subfield, y)), row.names = FALSE)

s_covs  <- unique(unlist(tests$covs))
missing <- setdiff(s_covs, names(clin_raw))
if (length(missing) > 0) stop("Covariates not in clinical file: ", paste(missing, collapse = ", "))

sdat <- clin_raw %>%
  dplyr::select(subject_id, all_of(c(group_var, s_covs)), all_of(tests$y[tests$src == "clin"])) %>%
  inner_join(dplyr::select(struct_raw, subject_id, all_of(tests$y[tests$src == "struct"])), by = "subject_id") %>%
  filter(as.character(subject_id) %in% included) %>%  # final sample
  prep_groups()

# Participants with inadequate right hippocampal segmentation are left out of right-hemisphere subfields
exclusions    <- read.csv("data/participant_exclusions.csv", colClasses = "character")
right_exclude <- exclusions$mdcid[exclusions$scope == "right_hippocampus"]

struct_results <- pmap_dfr(dplyr::select(tests, measure, subfield, y, covs), function(measure, subfield, y, covs) {
  d <- if (str_detect(subfield, "_right$")) filter(sdat, !(as.character(subject_id) %in% right_exclude)) else sdat
  fit_group_effect(d, y, covs, n_perm = n_perm_struct) %>%
    mutate(measure = !!measure, subfield = !!subfield, .before = 1)
}) %>%
  group_by(measure, term) %>%
  mutate(p_fdr = p.adjust(p_perm, method = "BH")) %>%   # within each measure, across subfields
  ungroup() %>%
  mutate(measure  = factor(measure, levels = names(struct_measures)),
         subfield = factor(subfield, levels = struct_subfields)) %>%
  arrange(measure, subfield)

# ------------------------------------------------------------
# 5. (B) FC GROUP EFFECT AFTER ADJUSTING FOR MORPHOMETRY
# ------------------------------------------------------------
fc_results <- pmap_dfr(outcomes, function(label, metric, roi) {
  y          <- paste0(metric, "__", roi)
  model_covs <- map(morph_sets, ~ fill_roi(c(base_covs, .x), roi))
  d <- drop_na(dat, all_of(unique(c(y, group_var, unlist(model_covs)))))   # same participants in every model of a measure
  imap_dfr(model_covs, ~ fit_group_effect(d, y, .x) %>% mutate(model = .y, .before = 1)) %>%
    mutate(outcome = label, .before = 1)
}) %>%
  dplyr::select(-p_perm) %>%
  mutate(model   = factor(model, levels = names(morph_sets)),
         outcome = factor(outcome, levels = outcomes$label)) %>%
  arrange(outcome, model)

# ------------------------------------------------------------
# 6. FORMATTED TABLES, SUMMARIES, OUTPUT
# ------------------------------------------------------------
fmt_num <- function(x, digits = 3) formatC(signif(x, digits), digits = digits, format = "fg", flag = "#")
fmt_p   <- function(p) ifelse(p < .001, "< .001", sub("^0", "", sprintf("%.3f", p)))

stat_cols <- function(r, perm = FALSE) {
  out <- tibble(
    N            = r$n,
    beta         = fmt_num(r$beta),
    SE           = fmt_num(r$se),
    t            = sprintf("%.2f", r$t),
    df           = r$df,
    `95% CI`     = paste0("[", fmt_num(r$ci_low), ", ", fmt_num(r$ci_high), "]"),
    `Partial R2` = sprintf("%.3f", r$partial_r2),
    `Adj R2`     = sprintf("%.3f", r$adj_r2),
    p_raw        = fmt_p(r$p_raw)
  )
  if (perm) {
    out$p_perm <- fmt_p(r$p_perm)
    out$p_FDR  <- fmt_p(r$p_fdr)
  }
  out
}

struct_table <- bind_cols(transmute(struct_results, Measure = measure, Subfield = subfield),
                          stat_cols(struct_results, perm = TRUE))
fc_table     <- bind_cols(transmute(fc_results, `FC measure` = outcome, Model = model),
                          stat_cols(fc_results))

cat("\n==== (A) Group differences in subfield structure ====\n")
print(as.data.frame(struct_table), right = FALSE, row.names = FALSE)
struct_results %>%
  group_by(Measure = measure) %>%
  summarise(`subfields tested` = n(),
            `p_FDR < .05`      = sum(p_fdr < .05),
            significant        = paste(subfield[p_fdr < .05], collapse = ", "),
            .groups = "drop") %>%
  as.data.frame() %>% print(row.names = FALSE)

cat("\n==== (B) FC group effect adjusted for morphometry ====\n")
print(as.data.frame(fc_table), right = FALSE, row.names = FALSE)
fc_results %>%
  group_by(`FC measure` = outcome) %>%
  summarise(
    `sig in all models (p_raw < .05)` = all(p_raw < .05),
    `largest p_raw`                   = fmt_p(max(p_raw)),
    .groups = "drop"
  ) %>%
  as.data.frame() %>% print(row.names = FALSE)

write.csv(struct_table,   file.path(out_dir, "supp_table_structure_group_differences.csv"), row.names = FALSE)
write.csv(struct_results, file.path(out_dir, "supp_table_structure_group_differences_numeric.csv"), row.names = FALSE)
write.csv(fc_table,       file.path(out_dir, "supp_table_group_effect_morphometry_adjusted.csv"), row.names = FALSE)
write.csv(fc_results,     file.path(out_dir, "supp_table_group_effect_morphometry_adjusted_numeric.csv"), row.names = FALSE)
