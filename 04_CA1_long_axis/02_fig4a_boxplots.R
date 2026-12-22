# Left CA1 connectivity strength along the hippocampal long axis, by group (Figure 4a)
# Violins with box plots and individual participants for each bin; anterior (bin 1) is on the left.
# Stars mark bins with a significant group difference (FDR-corrected p < 0.05, from 01_long_axis_bin_model.R).

library(ggplot2)
library(dplyr)

results_dir <- "results/CA1_long_axis"


# ------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------

bins <- read.csv(file.path(results_dir, "bin_strength_long.csv")) %>%
  filter(!is.na(strength)) %>%
  mutate(group = factor(group, levels = c("HC", "MDD")),
         bin   = factor(bin))
n_bins <- nlevels(bins$bin)

# Bins with a significant group difference
stars <- read.csv(file.path(results_dir, "per_bin_group_effects.csv")) %>%
  filter(p_fdr < 0.05) %>%
  mutate(y = max(bins$strength) + 0.08 * diff(range(bins$strength)))


# ------------------------------------------------------------
# 2. PLOT
# ------------------------------------------------------------

group_colors <- c("HC" = "grey70", "MDD" = "#9ecae1")   # same as Figure 2c
base_size    <- 14
dodge        <- 0.8   # distance between HC and MDD within a bin

p <- ggplot(bins, aes(x = bin, y = strength, fill = group)) +

  # Alternating background band per bin
  annotate("rect", xmin = 1:n_bins - 0.5, xmax = 1:n_bins + 0.5, ymin = -Inf, ymax = Inf,
           fill = rep(c("#EFEFEF", "#FAFAFA"), length.out = n_bins)) +

  # Violins, participants and box plots
  geom_violin(alpha = 0.75, width = 0.75, scale = "width", trim = FALSE, color = NA,
              position = position_dodge(width = dodge)) +
  geom_point(color = "black", shape = 21, size = 1.2, stroke = 0.3, show.legend = FALSE,
             position = position_jitterdodge(jitter.width = 0.22, dodge.width = dodge, seed = 1)) +
  geom_boxplot(aes(group = interaction(bin, group)), outlier.shape = NA, width = 0.22,
               fill = "white", alpha = 0.75, color = "black", linewidth = 0.5,
               position = position_dodge(width = dodge), show.legend = FALSE) +

  # Significance lines and stars
  geom_segment(data = stars, aes(x = bin - 0.1, xend = bin + 0.1, y = y, yend = y),
               inherit.aes = FALSE, linewidth = 0.45) +
  geom_text(data = stars, aes(x = bin, y = y), label = "*",
            inherit.aes = FALSE, vjust = 0.1, size = 9) +

  # Anterior and posterior labels under the axis
  annotate("text", x = c(0.5, n_bins + 0.5), y = -Inf, label = c("Anterior", "Posterior"),
           hjust = c(0, 1), vjust = 3.6, fontface = "italic", family = "Helvetica",
           size = 0.8 * base_size / .pt) +
  coord_cartesian(clip = "off") +
  scale_x_discrete(expand = c(0, 0)) +
  scale_y_continuous(expand = expansion(mult = c(0.03, 0.1))) +   # room for the stars

  scale_fill_manual(values = group_colors) +
  labs(x = "Hippocampal long-axis bin",
       y = "Left CA1 connectivity strength",
       fill = NULL) +

  theme_classic(base_size = base_size, base_family = "Helvetica") +
  theme(
    axis.text          = element_text(colour = "grey30"),
    axis.line          = element_line(linewidth = 0.7),
    axis.ticks         = element_line(linewidth = 0.7),
    legend.position    = "top",
    legend.margin      = margin(0, 0, 0, 0),
    legend.box.spacing = unit(2, "mm"),
    legend.key.size    = unit(4, "mm"),
    plot.margin        = margin(5, 8, 5, 5)
  )


# ------------------------------------------------------------
# 3. SAVE
# ------------------------------------------------------------

ggsave(file.path(results_dir, "Fig4a_CA1_long_axis_violins.pdf"), p,
       width = 140, height = 95, units = "mm", useDingbats = FALSE)
ggsave(file.path(results_dir, "Fig4a_CA1_long_axis_violins.png"), p,
       width = 140, height = 95, units = "mm", dpi = 600)
