# Supplementary Figures 1 (subfield volumes), 3 (medication status) and 4 (comorbid anxiety)
# Input:  results/graph_metrics/, data/clinical_mdd_hc.csv, data/included_subjects_mdd.csv
# Output: three PDFs in results/figures/
library(tidyverse)
library(ggbeeswarm)
library(rstatix)
library(ggpubr)
library(patchwork)
library(emmeans)

dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)

# Load data
metrics <- read.csv("results/graph_metrics/zero_negative/hippocampal_subfield_node_metrics_long.csv")

# Final sample (25 MDD, 30 HC)
included <- read.csv("data/included_subjects_mdd.csv", colClasses = "character")
clinical <- read.csv("data/clinical_mdd_hc.csv")
clinical <- clinical[as.character(clinical$mdcid) %in% included$mdcid, ]

# Any current comorbid anxiety disorder (used for Supp. Fig. 4)
anxiety_cols <- c("gad", "sad", "panic", "agor_nopanic", "spec_phob", "anx_NOS")
clinical$has_anx <- rowSums(clinical[, anxiety_cols], na.rm = TRUE) > 0

# Merge
df <- metrics %>%
  left_join(clinical, by = c("subject_id" = "mdcid"))

#### SUPPLEMENTARY FIGURE 3: MEDICATION STATUS ####
# 1. Filter ROIs and prepare long-format data
plot_df <- df %>%
  dplyr::filter(roi %in% c("CA1_left", "CA2_left", "CA4_left")) %>%
  dplyr::select(
    subject_id,
    roi,
    clinical,
    age,
    current_psych_meds,
    strength,
    clustering_coefficient,
    closeness_centrality,
    betweenness_centrality,
    all_of(c("CA1_left_stand_volume", "CA2_left_stand_volume", "CA4_left_stand_volume")),
    gender,
    mirqc_fd_mean
  ) %>%
  # Volume covariate = volume of the subfield the metric comes from
  dplyr::mutate(
    volume_covar = case_when(
      roi == "CA1_left" ~ CA1_left_stand_volume,
      roi == "CA2_left" ~ CA2_left_stand_volume,
      roi == "CA4_left" ~ CA4_left_stand_volume
    ),
    group = case_when(
      clinical == "HC" ~ "HC",
      clinical != "HC" & current_psych_meds == 0 ~ "MDD \nNo meds",
      clinical != "HC" & current_psych_meds == 1 ~ "MDD \nOn meds",
      TRUE ~ NA_character_
    )
  ) %>%
  dplyr::filter(!is.na(group)) %>%
  dplyr::mutate(
    group = factor(
      group,
      levels = c("HC", "MDD \nOn meds", "MDD \nNo meds")
    )
  ) %>%
  pivot_longer(
    cols = c(strength, clustering_coefficient, closeness_centrality, betweenness_centrality),
    names_to = "raw_metric",
    values_to = "value"
  ) %>%
  # Keep Strength, CC, Closeness for CA1_left, CC for CA2_left, Betweenness for CA4_left
  dplyr::filter(
    (roi == "CA1_left" & raw_metric %in% c("strength", "clustering_coefficient", "closeness_centrality")) |
      (roi == "CA2_left" & raw_metric == "clustering_coefficient") |
      (roi == "CA4_left" & raw_metric == "betweenness_centrality")
  ) %>%
  dplyr::mutate(
    metric = case_when(
      roi == "CA1_left" & raw_metric == "strength" ~ "CA1 Left\nStrength",
      roi == "CA1_left" & raw_metric == "clustering_coefficient" ~ "CA1 Left\nClustering Coeff.",
      roi == "CA1_left" & raw_metric == "closeness_centrality" ~ "CA1 Left\nCloseness Centrality",
      roi == "CA2_left" & raw_metric == "clustering_coefficient" ~ "CA2 Left\nClustering Coeff.",
      roi == "CA4_left" & raw_metric == "betweenness_centrality" ~ "CA4 Left\nBetweenness Centrality"
    ),
    metric = factor(
      metric,
      levels = c(
        "CA1 Left\nStrength",
        "CA1 Left\nClustering Coeff.",
        "CA1 Left\nCloseness Centrality",
        "CA2 Left\nClustering Coeff.",
        "CA4 Left\nBetweenness Centrality"
      )
    )
  )

# Color palettes
group_colors <- c(
  "HC" = "grey70",
  "MDD \nOn meds" = "#9ecae1",
  "MDD \nNo meds" = "#3182bd"
)
point_colors <- c(
  "HC" = "grey35",
  "MDD \nOn meds" = "#08519c",
  "MDD \nNo meds" = "#08306b"
)

# 2. Calculate Pairwise Comparisons with Covariates
adj_df_meds <- plot_df %>%
  group_by(metric) %>%
  group_modify(~ {
    fit <- lm(value ~ group + age + gender + mirqc_fd_mean + volume_covar, data = .x)
    emm <- emmeans(fit, ~ group)
    pairs_df <- as.data.frame(pairs(emm, adjust = "none"))
    
    pairs_df %>%
      transmute(
        group1 = gsub(" - .*", "", contrast),
        group2 = gsub(".* - ", "", contrast),
        p = p.value
      )
  }) %>%
  add_xy_position(x = "group", step.increase = 0.08, data = plot_df, formula = value ~ group) %>%
  ungroup() %>%
  mutate(sig_label = ifelse(p < 0.05, "*", "n.s."))

# 3. Dynamic positioning for p-value bracket height per panel
adj_df_meds <- adj_df_meds %>%
  group_by(metric) %>%
  mutate(
    # Automatically compute starting bracket height and step size based on data range
    panel_max = max(plot_df$value[plot_df$metric == first(metric)], na.rm = TRUE),
    panel_range = diff(range(plot_df$value[plot_df$metric == first(metric)], na.rm = TRUE)),
    base_y = panel_max + (panel_range * 0.08),
    step = panel_range * 0.12,
    y.position = base_y + (row_number() - 1) * step
  ) %>%
  ungroup()

# 4. Generate Plot
p <- ggplot(
  plot_df,
  aes(
    x = group,
    y = value,
    fill = group,
    color = group
  )
) +
  geom_violin(
    alpha = 0.35,
    width = 0.9,
    trim = FALSE,
    linewidth = 0.4
  ) +
  geom_boxplot(
    width = 0.18,
    outlier.shape = NA,
    alpha = 0.85,
    color = "black",
    fill = "white",
    linewidth = 0.5
  ) +
  geom_quasirandom(
    aes(color = group),
    size = .75,
    alpha = 0.4,
    width = 0.12
  ) +
  facet_wrap(
    ~metric,
    nrow = 1,
    scales = "free_y"
  ) +
  scale_fill_manual(values = group_colors) +
  scale_color_manual(values = point_colors) +
  labs(
    x = NULL,
    y = NULL
  ) +
  theme_classic(base_size = 15) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    strip.background = element_blank(),
    strip.text = element_text(face = "bold", lineheight = 0.95, size = 13),
    legend.position = "none",
    panel.spacing = unit(1.2, "lines"),
    plot.margin = margin(10, 10, 10, 10)
  ) +
  stat_pvalue_manual(
    adj_df_meds,
    label = "sig_label",
    tip.length = 0.01,
    bracket.size = 0.35,
    size = 4.2,
    hide.ns = FALSE,
    inherit.aes = FALSE
  )


p

# 5. Save with expanded width to comfortably fit 5 panels
ggsave(
  filename = "results/figures/SuppFig3_by_medication.pdf",
  plot = p,
  width = 18,
  height = 6
)

#### SUPPLEMENTARY FIGURE 1: VOLUMES ####
# 1. Define columns
subfield_names <- c("CA1_left", "CA1_right", "CA2_left", "CA2_right", 
                    "CA3_left", "CA3_right", "CA4_left", "CA4_right", 
                    "DG_left", "DG_right", "subiculum_left", "subiculum_right")
vol_cols <- paste0(subfield_names, "_volume")

# Inadequate right hippocampal segmentation: left out of the right-hemisphere panels only
exclusions <- read.csv("data/participant_exclusions.csv", colClasses = "character")
right_exclude <- exclusions$mdcid[exclusions$scope == "right_hippocampus"]

# 2. Wrangle data
plot_df_both <- clinical %>%
  dplyr::select(mdcid, clinical, dplyr::all_of(vol_cols)) %>%
  dplyr::filter(!is.na(clinical)) %>%
  dplyr::mutate(clinical = ifelse(clinical == "Clinical", "MDD", clinical)) %>%
  dplyr::mutate(clinical = factor(clinical, levels = c("HC", "MDD"))) %>%
  tidyr::pivot_longer(
    cols = dplyr::all_of(vol_cols),
    names_to = "region",
    values_to = "volume"
  ) %>%
  dplyr::mutate(
    hemisphere = case_when(
      grepl("_left_volume$", region) ~ "Left",
      grepl("_right_volume$", region) ~ "Right"
    ),
    base_subfield = gsub("_left_volume$|_right_volume$", "", region),
    base_subfield = case_when(
      base_subfield == "subiculum" ~ "Subiculum",
      TRUE ~ toupper(base_subfield) 
    ),
    base_subfield = factor(base_subfield, levels = c("CA1", "CA2", "CA3", "CA4", "DG", "Subiculum"))
  ) %>%
  dplyr::filter(!(hemisphere == "Right" & mdcid %in% right_exclude))

# Check: 25 MDD and 30 HC on the left, 23 MDD and 29 HC on the right
plot_df_both %>% dplyr::distinct(mdcid, clinical, hemisphere) %>% dplyr::count(hemisphere, clinical) %>% print()

# 3. Colors 
group_colors <- c("HC" = "grey70", "MDD" = "#3182bd")
point_colors <- c("HC" = "grey35", "MDD" = "#08306b")

# 4. Build the Top Plot (Left Hemisphere)
p_left <- ggplot(
  plot_df_both %>% filter(hemisphere == "Left"), 
  aes(x = clinical, y = volume, fill = clinical, color = clinical)
) +
  geom_violin(alpha = 0.35, width = 0.9, trim = FALSE, linewidth = 0.4) +
  geom_boxplot(width = 0.18, outlier.shape = NA, alpha = 0.85, color = "black", fill = "white", linewidth = 0.5) +
  facet_wrap(~ base_subfield, nrow = 1, scales = "free_y") +
  scale_fill_manual(values = group_colors) +
  scale_color_manual(values = point_colors) +
  labs(
    title = "Bilateral Hippocampal Subfield Volumes by Diagnosis",
    x = NULL,
    y = expression(atop(bold("Left"), "Volume (" * mm^3 * ")")) # Labels the Y axis
  ) +
  theme_classic(base_size = 15) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    strip.background = element_blank(),
    strip.text = element_text(face = "bold", size = 13),
    legend.position = "none",
    axis.text.x = element_blank(), # Hides x-axis text on top plot so they stitch seamlessly
    axis.ticks.x = element_blank()
  )

# 5. Build the Bottom Plot (Right Hemisphere)
p_right <- ggplot(
  plot_df_both %>% filter(hemisphere == "Right"), 
  aes(x = clinical, y = volume, fill = clinical, color = clinical)
) +
  geom_violin(alpha = 0.35, width = 0.9, trim = FALSE, linewidth = 0.4) +
  geom_boxplot(width = 0.18, outlier.shape = NA, alpha = 0.85, color = "black", fill = "white", linewidth = 0.5) +
  facet_wrap(~ base_subfield, nrow = 1, scales = "free_y") +
  scale_fill_manual(values = group_colors) +
  scale_color_manual(values = point_colors) +
  labs(
    x = NULL,
    y = expression(atop(bold("Right"), "Volume (" * mm^3 * ")")) # Labels the Y axis
  ) +
  theme_classic(base_size = 15) +
  theme(
    strip.background = element_blank(),
    strip.text = element_blank(), # Hides the CA1, CA2 titles on the bottom plot to prevent redundancy
    legend.position = "none"
  )

# 6. Stitch them together using patchwork
p_final <- p_left / p_right

p_final

# Save the plot
ggsave(
  filename = "results/figures/SuppFig1_subfield_volumes.pdf", 
  plot = p_final, 
  width = 18, 
  height = 9 
)


#### SUPPLEMENTARY FIGURE 4: COMORBID ANXIETY ####
plot_df <- df %>%
  dplyr::filter(roi %in% c("CA1_left", "CA2_left", "CA4_left")) %>%
  dplyr::select(
    subject_id,
    roi,
    clinical,
    age,
    current_psych_meds,
    strength,
    clustering_coefficient,
    closeness_centrality,
    betweenness_centrality,
    all_of(c("CA1_left_stand_volume", "CA2_left_stand_volume", "CA4_left_stand_volume")),
    gender,
    mirqc_fd_mean,
    has_anx
  ) %>%
  dplyr::mutate(
    # Volume covariate = volume of the subfield the metric comes from
    volume_covar = case_when(
      roi == "CA1_left" ~ CA1_left_stand_volume,
      roi == "CA2_left" ~ CA2_left_stand_volume,
      roi == "CA4_left" ~ CA4_left_stand_volume
    ),
    # HC, and MDD without or with a comorbid anxiety disorder
    group = case_when(
      clinical == "HC" ~ "HC",
      !has_anx ~ "MDD \nNo Anx",
      has_anx ~ "MDD \nYes Anx"
    )
  ) %>%
  dplyr::filter(!is.na(group)) %>% 
  dplyr::mutate(
    group = factor(
      group,
      levels = c("HC", "MDD \nNo Anx", "MDD \nYes Anx")
    )
  ) %>%
  pivot_longer(
    cols = c(strength, clustering_coefficient, closeness_centrality, betweenness_centrality),
    names_to = "raw_metric",
    values_to = "value"
  ) %>%
  # Keep 3 metrics for CA1_left, CC for CA2_left, Betweenness for CA4_left
  dplyr::filter(
    (roi == "CA1_left" & raw_metric %in% c("strength", "clustering_coefficient", "closeness_centrality")) |
      (roi == "CA2_left" & raw_metric == "clustering_coefficient") |
      (roi == "CA4_left" & raw_metric == "betweenness_centrality")
  ) %>%
  dplyr::mutate(
    metric = case_when(
      roi == "CA1_left" & raw_metric == "strength" ~ "CA1 Left\nStrength",
      roi == "CA1_left" & raw_metric == "clustering_coefficient" ~ "CA1 Left\nClustering Coeff.",
      roi == "CA1_left" & raw_metric == "closeness_centrality" ~ "CA1 Left\nCloseness Centrality",
      roi == "CA2_left" & raw_metric == "clustering_coefficient" ~ "CA2 Left\nClustering Coeff.",
      roi == "CA4_left" & raw_metric == "betweenness_centrality" ~ "CA4 Left\nBetweenness Centrality"
    ),
    metric = factor(
      metric,
      levels = c(
        "CA1 Left\nStrength",
        "CA1 Left\nClustering Coeff.",
        "CA1 Left\nCloseness Centrality",
        "CA2 Left\nClustering Coeff.",
        "CA4 Left\nBetweenness Centrality"
      )
    )
  )

# Custom color palettes matching your 3 groups
group_colors <- c(
  "HC"            = "grey70",
  "MDD \nNo Anx"  = "#6baed6",
  "MDD \nYes Anx" = "#9e9ac8"
)

point_colors <- c(
  "HC"            = "grey30",
  "MDD \nNo Anx"  = "#08519c",
  "MDD \nYes Anx" = "#54278f"
)


# 2. Linear Model & Pairwise Comparisons
target_levels <- c("HC", "MDD \nNo Anx", "MDD \nYes Anx")

adj_df_anx <- plot_df %>%
  group_by(metric) %>%
  group_modify(~ {
    fit <- lm(value ~ group + age + gender + mirqc_fd_mean + volume_covar, data = .x)
    
    emm <- emmeans(fit, ~ group)
    pairs_df <- as.data.frame(pairs(emm, adjust = "none"))
    
    pairs_df %>%
      transmute(
        group1 = gsub(" - .*", "", contrast),
        group2 = gsub(".* - ", "", contrast),
        p = p.value
      )
  }) %>%
  add_xy_position(x = "group", step.increase = 0.08, data = plot_df, formula = value ~ group) %>%
  ungroup() %>%
  mutate(sig_label = ifelse(p < 0.05, "*", "n.s."))

# Dynamic positioning: calculate width from group positions so widest bar is ALWAYS ON TOP
adj_df_anx <- adj_df_anx %>%
  mutate(
    pos1 = match(group1, target_levels),
    pos2 = match(group2, target_levels),
    bracket_width = abs(pos2 - pos1)
  ) %>%
  group_by(metric) %>%
  arrange(bracket_width, .by_group = TRUE) %>%
  mutate(
    panel_max = max(plot_df$value[plot_df$metric == first(metric)], na.rm = TRUE),
    panel_range = diff(range(plot_df$value[plot_df$metric == first(metric)], na.rm = TRUE)),
    
    # Lowered from 0.18 to 0.08 to bring bottom bracket closer to data
    base_y = panel_max + (panel_range * 0.08),
    
    # Reduced step size from 0.14 to 0.10 for tighter bracket stacking
    step = panel_range * 0.10,
    
    y.position = base_y + (row_number() - 1) * step
  ) %>%
  ungroup() %>%
  select(-pos1, -pos2)
# plotting
p <- ggplot(
  plot_df,
  aes(
    x = group,
    y = value,
    fill = group,
    color = group
  )
) +
  geom_violin(
    alpha = 0.35,
    width = 0.85,
    trim = FALSE,
    linewidth = 0.4
  ) +
  geom_boxplot(
    width = 0.18,
    outlier.shape = NA,
    alpha = 0.85,
    color = "black",
    fill = "white",
    linewidth = 0.5
  ) +
  geom_quasirandom(
    aes(color = group),
    size = .75,
    alpha = 0.4,
    width = 0.12
  ) +
  facet_wrap(
    ~metric,
    nrow = 1,
    scales = "free_y"
  ) +
  scale_fill_manual(values = group_colors) +
  scale_color_manual(values = point_colors) +
  labs(
    x = NULL,
    y = NULL
  ) +
  theme_classic(base_size = 15) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    strip.background = element_blank(),
    strip.text = element_text(face = "bold", lineheight = 0.95, size = 13),
    legend.position = "none",
    panel.spacing = unit(1.2, "lines"),
    plot.margin = margin(10, 10, 10, 10),
    axis.text.x = element_text(angle = 0, hjust = 0.5, lineheight = 0.9)
  ) +
  stat_pvalue_manual(
    adj_df_anx,
    label = "sig_label",
    tip.length = 0.01,
    bracket.size = 0.35,
    size = 4.2,
    hide.ns = FALSE,
    inherit.aes = FALSE
  )

p

# Save output wide enough for 5 panels
ggsave(
  filename = "results/figures/SuppFig4_by_comorbid_anxiety.pdf",
  plot = p,
  width = 18,
  height = 5
)

