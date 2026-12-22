# Figure 2c: the five graph metrics that differed between groups
# Input:  results/graph_metrics/, data/clinical_all.csv
# Output: results/figures/Fig2c_graph_metrics.png
library(tidyverse)
library(ggbeeswarm)

# Load data
metrics <- read.csv("results/graph_metrics/zero_negative/hippocampal_subfield_node_metrics_long.csv")
clinical <- read.csv("data/clinical_all.csv")

# Merge
df <- metrics %>%
  left_join(clinical, by = c("subject_id" = "mdcid"))

# 1. Define the 5 ROI x Metric combinations
targets <- tibble::tribble(
  ~roi,        ~metric,
  "CA1_left",  "strength",
  "CA1_left",  "clustering_coefficient",
  "CA1_left",  "closeness_centrality",
  "CA2_left",  "clustering_coefficient",
  "CA4_left",  "betweenness_centrality"
)

# 2. Filter and reshape data dynamically
plot_df <- df %>%
  dplyr::filter(roi %in% targets$roi) %>%
  dplyr::mutate(
    clinical = case_when(
      clinical %in% c("Clinical", "MDD") ~ "MDD",
      clinical %in% c(1, "1", "HC", "Control") ~ "HC",
      TRUE ~ as.character(clinical)
    )
  ) %>%
  pivot_longer(
    cols = all_of(unique(targets$metric)),  # all_of: a misspelled metric now errors
    names_to = "metric",
    values_to = "value"
  ) %>%
  dplyr::inner_join(targets, by = c("roi", "metric")) %>%
  dplyr::mutate(
    panel_id = paste(roi, metric, sep = "__")
  )

# 3. Define nice labels and factor order for the 5 facets
panel_labs <- c(
  "CA1_left__strength"               = "L CA1\nStrength",
  "CA1_left__clustering_coefficient" = "L CA1\nClustering Coef.",
  "CA1_left__closeness_centrality"   = "L CA1\nCloseness Cent.",
  "CA2_left__clustering_coefficient" = "L CA2\nClustering Coef.",
  "CA4_left__betweenness_centrality"   = "L CA4\nBetweenness Cent."
)

panel_levels <- names(panel_labs)

plot_df$panel_id <- factor(plot_df$panel_id, levels = panel_levels)

# 4. Color Palettes
group_colors <- c(
  "HC"  = "grey70",
  "MDD" = "#9ecae1"
)

# Overall sample sizes for x-axis
group_n <- plot_df %>%
  dplyr::distinct(subject_id, clinical) %>%
  dplyr::count(clinical) %>%
  dplyr::mutate(label = clinical)

x_labs <- setNames(group_n$label, group_n$clinical)

# 5. Dynamic annotation placement for all 5 facets
ann_df <- plot_df %>%
  dplyr::group_by(panel_id) %>%
  dplyr::summarise(
    y = max(value, na.rm = TRUE) + 0.08 * diff(range(value, na.rm = TRUE)),
    .groups = "drop"
  ) %>%
  dplyr::mutate(
    x1 = 1,
    x2 = 2,
    xmid = 1.5,
    star = "*"
  )

# Size of the significance stars
star_size  <- 10
star_vjust <- 0.1    # larger number = star closer to the line

# 6. Plot Construction
p <- ggplot(
  plot_df,
  aes(
    x = clinical,
    y = value,
    fill = clinical,
    color = clinical
  )
) +
  geom_violin(
    alpha = 0.75,       # same as Fig. 4a
    width = 0.9,
    trim = FALSE,
    color = NA          # no outline
  ) +
  geom_quasirandom(
    aes(fill = clinical),
    color = "black",
    pch = 21,
    size = 1.2,
    stroke = 0.3,       # outline thickness
    alpha = 1,
    width = 0.15
  ) +
  geom_boxplot(
    width = 0.15,
    outlier.shape = NA,
    fill = "white",
    alpha = 0.75,       # same as Fig. 4a
    color = "black",
    linewidth = 0.5
  ) +
  geom_segment(
    data = ann_df,
    aes(x = 1.25, xend = 1.75, y = y, yend = y),
    inherit.aes = FALSE,
    linewidth = 0.45
  ) +
  geom_text(
    data = ann_df,
    aes(x = xmid, y = y, label = star),
    inherit.aes = FALSE,
    vjust = star_vjust,
    size = star_size
  ) +
  facet_wrap(
    ~panel_id,
    ncol = 5,
    scales = "free_y",
    labeller = as_labeller(panel_labs),
    strip.position = "top",
    axes = "all"
  ) +
  scale_y_continuous(expand = expansion(mult = c(0.05, 0.12))) +   # room for the stars
  scale_fill_manual(values = group_colors) +
  scale_x_discrete(labels = x_labs) +
  labs(
    title = "",
    x = NULL,
    y = NULL,
    caption = "* FDR-corrected p < 0.05"
  ) +
  theme_classic(base_size = 18, base_family = "Arial") +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    strip.background = element_blank(),
    strip.placement = "outside",
    strip.text = element_text(face = "plain", size = 14),
    legend.position = "none",
    panel.spacing.x = unit(1.2, "lines"),
    panel.spacing.y = unit(1.5, "lines"),
    plot.margin = margin(10, 10, 10, 10),
    plot.caption = element_text(
      hjust = 1,
      size = 14
    )
  )

if (interactive()) print(p)

dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)
ggsave(
  filename = "results/figures/Fig2c_graph_metrics.png",
  plot = p,
  width = 13,
  height = 3.6,
  units = "in",
  dpi = 600
)
