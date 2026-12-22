# Correlations between significant connectivity measures and symptoms in MDD (Supplementary Figure 2)
# Input:  results/graph_metrics/, results/network_strength/, data/clinical_all.csv, data/included_subjects_mdd.csv
# Output: results/figures/SuppFig2_symptom_correlations.png, results/symptom_associations/partial_spearman_results.csv
# Partial Spearman, adjusted for age, sex, head motion, medication and subfield standardized volume
# FDR across all 84 tests
library(tidyverse)
library(ppcor)

# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

metrics <- read.csv(
  "results/graph_metrics/zero_negative/hippocampal_subfield_node_metrics_long.csv"
)

clinical <- read.csv(
  "data/clinical_all.csv"
)

# Final sample (25 MDD, 30 HC)
included <- read.csv("data/included_subjects_mdd.csv", colClasses = "character")
clinical <- subset(clinical, as.character(mdcid) %in% included$mdcid)

# Merge
df <- metrics %>%
  left_join(clinical, by = c("subject_id" = "mdcid"))


# ------------------------------------------------------------
# 2. SIGNIFICANT GRAPH-THEORETIC MEASURES
# ------------------------------------------------------------

graph_df <- df %>%
  filter(roi == "CA1_left") %>%
  rename(
    CA1_strength = strength,
    CA1_clustering = clustering_coefficient,
    CA1_closeness = closeness_centrality
  ) %>%
  dplyr::select(
    subject_id,
    clinical,
    age,
    gender,
    current_psych_meds,
    mirqc_fd_mean,
    CA1_left_stand_volume,
    CA2_left_stand_volume,
    CA4_left_stand_volume,
    CA1_strength,
    CA1_clustering,
    CA1_closeness,
    rrs_score_brooding, 
    rrs_score_reflect, 
    rrs_score_dep_rel, 
    madrs_score, 
    shaps_score,
    bai_total
  )

# Need CA2 clustering separately
ca2_df <- df %>%
  filter(roi == "CA2_left") %>%
  dplyr::select(
    subject_id,
    clustering_coefficient
  ) %>%
  rename(
    CA2_clustering = clustering_coefficient
  )

ca4_df <- df %>%
  filter(roi == "CA4_left") %>%
  dplyr::select(
    subject_id,
    betweenness_centrality
  ) %>%
  rename(
    CA4_betweenness = betweenness_centrality
  )
graph_df <- graph_df %>%
  left_join(ca2_df, by = "subject_id")

graph_df <- graph_df %>%
  left_join(ca4_df, by = "subject_id")

# ------------------------------------------------------------
# 3. LOAD NETWORK-LEVEL CA1 DATA
# ------------------------------------------------------------

network_metrics <- read.csv(
  "results/network_strength/positive_only/ca1_network_strength_long.csv"
)

network_metrics <- network_metrics %>%
  filter(
    seed == "CA1_left"
  ) %>%
  dplyr::select(
    mdcid,
    network,
    strength_sum
  )

# Convert networks to columns
network_wide <- network_metrics %>%
  pivot_wider(
    names_from = network,
    values_from = strength_sum,
    names_prefix = "CA1_"
  )

# Merge network data with clinical data
network_df <- clinical %>%
  inner_join(network_wide, by = "mdcid")


# ------------------------------------------------------------
# 4. KEEP ONLY THE NINE SIGNIFICANT NETWORKS
# ------------------------------------------------------------

raw_network_predictors <- c(
  "CA1_Frontoparietal",
  "CA1_Visual2",
  "CA1_Language",
  "CA1_Dorsal-attention",
  "CA1_Posterior-Multimodal",
  "CA1_Visual1",
  "CA1_Cingulo-Opercular",
  "CA1_Somatomotor",
  "CA1_Default"
)

# Make names syntactically safe
network_df <- network_df %>%
  rename_with(
    ~ make.names(.x),
    starts_with("CA1_")
  )

# Updated names after make.names()
network_predictors <- make.names(raw_network_predictors)


# ------------------------------------------------------------
# 5. CLINICAL OUTCOMES
# ------------------------------------------------------------

# The six symptom scores shown in Supplementary Fig. 2 (14 measures x 6 scores = 84 tests)
outcomes <- c(
  "rrs_score_brooding",
  "rrs_score_reflect",
  "rrs_score_dep_rel",
  "madrs_score",
  "shaps_score",
  "bai_total"
)

outcome_labels <- c(
  rrs_score_brooding = "RRS Brooding",
  rrs_score_reflect = "RRS Reflection",
  rrs_score_dep_rel = "RRS Depression-related\nrumination",
  madrs_score = "MADRS",
  bai_total = "BAI",
  shaps_score = "SHAPS"
)


# ------------------------------------------------------------
# 6. GRAPH-THEORETIC PARTIAL SPEARMAN CORRELATIONS
# ------------------------------------------------------------

graph_predictors <- c(
  "CA1_strength",
  "CA1_clustering",
  "CA1_closeness",
  "CA2_clustering",
  "CA4_betweenness"
)

graph_labels <- c(
  CA1_strength = "Left CA1 strength",
  CA1_clustering = "Left CA1 clustering",
  CA1_closeness = "Left CA1 closeness",
  CA2_clustering = "Left CA2 clustering",
  CA4_betweenness = "Left CA4 betweenness"
)

graph_mdd <- graph_df %>%
  filter(clinical == "Clinical") %>%
  mutate(
    gender_num = as.numeric(as.factor(gender)),
    current_psych_meds_num = as.numeric(as.factor(current_psych_meds))
  )

# Same covariates for graph and network models:
# age, sex, mean FD, medication status + volume of the subfield the measure comes from
base_covariates <- c(
  "age",
  "gender_num",
  "mirqc_fd_mean",
  "current_psych_meds_num"
)

graph_results <- list()

for (x in graph_predictors) {
  
  # Select appropriate subfield volume covariate
  vol_covariate <- case_when(
    x == "CA2_clustering"  ~ "CA2_left_stand_volume",
    x == "CA4_betweenness" ~ "CA4_left_stand_volume",
    TRUE                   ~ "CA1_left_stand_volume"
  )
  graph_covariates <- c(base_covariates, vol_covariate)
  
  for (y in outcomes) {
    vars <- c(x, y, graph_covariates)
    
    if (!all(vars %in% names(graph_mdd))) {
      message("Skipping ", x, " ~ ", y, ": missing ", paste(setdiff(vars, names(graph_mdd)), collapse = ", "))
      next
    }
    
    temp <- graph_mdd %>%
      dplyr::select(all_of(vars)) %>%
      drop_na()
    
    if (nrow(temp) <= length(graph_covariates) + 2) {
      message("Skipping ", x, " ~ ", y, ": only ", nrow(temp), " complete cases")
      next
    }
    
    res <- tryCatch(
      pcor.test(
        x = temp[[x]],
        y = temp[[y]],
        z = temp[, graph_covariates],
        method = "spearman"
      ),
      error = function(e) NULL
    )
    
    if (!is.null(res)) {
      graph_results[[length(graph_results) + 1]] <- tibble(
        measure = x,
        outcome = y,
        rho = res$estimate,
        p_raw = res$p.value,
        n = res$n
      )
    }
  }
}

graph_results <- bind_rows(graph_results)


# ------------------------------------------------------------
# 7. NETWORK-LEVEL PARTIAL SPEARMAN CORRELATIONS
# ------------------------------------------------------------

network_mdd <- network_df %>%
  filter(clinical == "Clinical") %>%
  mutate(
    gender_num = as.numeric(as.factor(gender)),
    current_psych_meds_num = as.numeric(as.factor(current_psych_meds))
  )

# All network measures are left CA1, so they are adjusted for left CA1 volume
network_covariates <- c(base_covariates, "CA1_left_stand_volume")

network_results <- list()

for (x in network_predictors) {
  if (!x %in% names(network_mdd)) {
    warning(paste("Missing predictor:", x))
    next
  }
  
  for (y in outcomes) {
    vars <- c(x, y, network_covariates)
    
    if (!all(vars %in% names(network_mdd))) {
      message("Skipping ", x, " ~ ", y, ": missing ", paste(setdiff(vars, names(network_mdd)), collapse = ", "))
      next
    }
    
    temp <- network_mdd %>%
      dplyr::select(all_of(vars)) %>%
      drop_na()
    
    if (nrow(temp) <= length(network_covariates) + 2) {
      message("Skipping ", x, " ~ ", y, ": only ", nrow(temp), " complete cases")
      next
    }
    
    res <- tryCatch(
      pcor.test(
        x = temp[[x]],
        y = temp[[y]],
        z = temp[, network_covariates],
        method = "spearman"
      ),
      error = function(e) NULL
    )
    
    if (!is.null(res)) {
      network_results[[length(network_results) + 1]] <- tibble(
        measure = x,
        outcome = y,
        rho = res$estimate,
        p_raw = res$p.value,
        n = res$n
      )
    }
  }
}

network_results <- bind_rows(network_results)


# ------------------------------------------------------------
# 8. COMBINE RESULTS
# ------------------------------------------------------------

results <- bind_rows(
  graph_results,
  network_results
) %>%
  mutate(
    analysis_type = case_when(
      measure %in% graph_predictors ~ "Graph theory",
      measure %in% network_predictors ~ "Network",
      TRUE ~ NA_character_
    )
  )


# ------------------------------------------------------------
# 9. FDR CORRECTION
# ------------------------------------------------------------

# One FDR family across all graph and network tests, as stated in Methods
results <- results %>%
  mutate(
    p_fdr = p.adjust(p_raw, method = "fdr")
  )

# 84 tests (14 measures x 6 scores)
cat("Number of tests:", nrow(results), "\n")
if (nrow(results) != 84) stop("Expected 84 tests, found ", nrow(results))
dir.create("results/symptom_associations", showWarnings = FALSE, recursive = TRUE)
write.csv(results, "results/symptom_associations/partial_spearman_results.csv", row.names = FALSE)
print(results %>% count(analysis_type))
print(results %>% arrange(p_raw) %>% head(10))


# ------------------------------------------------------------
# 10. LABELS / ORDER (FIXED DICTIONARY MAPPING)
# ------------------------------------------------------------

measure_order <- c(
  graph_predictors,
  network_predictors
)

# Unified vector mapping syntactically valid names to publication labels
measure_labels <- c(
  graph_labels,
  CA1_Frontoparietal       = "Left CA1 - Frontoparietal",
  CA1_Visual2              = "Left CA1 - Visual2",
  CA1_Language             = "Left CA1 - Language",
  CA1_Dorsal.attention     = "Left CA1 - Dorsal-attention",
  CA1_Posterior.Multimodal = "Left CA1 - Posterior-multimodal",
  CA1_Visual1              = "Left CA1 - Visual1",
  CA1_Cingulo.Opercular    = "Left CA1 - Cingulo-opercular",
  CA1_Somatomotor          = "Left CA1 - Somatomotor",
  CA1_Default              = "Left CA1 - Default mode"
)

outcome_order <- outcomes

results <- results %>%
  mutate(
    measure = factor(
      measure,
      levels = rev(measure_order)
    ),
    outcome = factor(
      outcome,
      levels = outcome_order
    )
  )


# ------------------------------------------------------------
# 11. ANNOTATION
# ------------------------------------------------------------

results <- results %>%
  mutate(
    # Format rho to 2 decimal places
    annotation = sprintf("%.2f", rho)
  )

# ------------------------------------------------------------
# 12. HEATMAP
# ------------------------------------------------------------

p <- ggplot(
  results,
  aes(
    x = outcome,
    y = measure,
    fill = rho
  )
) +
  geom_tile(
    color = "white",
    linewidth = 0.6
  ) +
  geom_text(
    aes(label = annotation),
    size = 3.0,
    lineheight = 0.9
  ) +
  scale_fill_gradient2(
    low = "#2166AC",
    mid = "white",
    high = "#B2182B",
    midpoint = 0,
    limits = c(-1, 1),
    name = "Partial\nSpearman ρ"
  ) +
  scale_x_discrete(
    labels = outcome_labels
  ) +
  scale_y_discrete(
    labels = measure_labels
  ) +
  labs(
    x = NULL,
    y = NULL
  ) +
  theme_minimal(
    base_size = 12
  ) +
  theme(
    panel.grid = element_blank(),
    axis.text.x = element_text(
      angle = 45,
      hjust = 1,
      vjust = 1,
      color = "black"
    ),
    axis.text.y = element_text(
      color = "black"
    ),
    legend.title = element_text(
      size = 10
    ),
    legend.text = element_text(
      size = 9
    ),
    plot.margin = margin(
      10, 10, 10, 10
    )
  )

print(p)

# Save
dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)
ggsave(
  "results/figures/SuppFig2_symptom_correlations.png",
  p,
  width = 9.5,
  height = 9,
  dpi = 600,
  bg = "white"
)
