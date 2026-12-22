# CA1 vs OTHER LEFT SUBFIELDS
# (Supplementary Table 10, Supplementary Figure 5)
# Input:  results/graph_metrics/, data/clinical_all.csv
# Output: results/CA1_vs_other_subfields/
# 10,000 permutations of group labels; FDR across the 5 comparisons with CA1

library(tidyverse)
library(lme4)
library(lmerTest)

# ------------------------------------------------------------
# 0. SETTINGS
# ------------------------------------------------------------

metrics_file <- "results/graph_metrics/zero_negative/hippocampal_subfield_node_metrics_long.csv"

clinical_file <- "data/clinical_all.csv"

out_dir <- "results/CA1_vs_other_subfields"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

n_perm <- 10000
set.seed(2026)

# CA1 must be first: it is the reference level of the model
subfields       <- c("CA1_left", "CA2_left", "CA3_left", "CA4_left", "DG_left", "subiculum_left")
other_subfields <- subfields[-1]
subfield_labels <- c("CA1", "CA2", "CA3", "CA4", "DG", "Subiculum")


# ------------------------------------------------------------
# 1. LOAD AND MERGE DATA
# ------------------------------------------------------------

metrics  <- read.csv(metrics_file)
clinical <- read.csv(clinical_file)

df <- metrics %>%
  filter(roi %in% subfields) %>%
  left_join(clinical, by = c("subject_id" = "mdcid")) %>%
  mutate(
    group    = factor(ifelse(clinical == "Clinical", "MDD", "HC"), levels = c("HC", "MDD")),
    subfield = factor(roi, levels = subfields),
    sex      = factor(gender)
  )

# Each row gets the standardized volume of its own subfield (e.g. CA1_left_stand_volume)
df$volume <- NA
for (s in subfields) {
  rows <- df$roi == s
  df$volume[rows] <- df[[paste0(s, "_stand_volume")]][rows]
}

# confirming correct size
df %>% distinct(subject_id, group) %>% count(group) %>% print()


# ------------------------------------------------------------
# 2. STANDARDIZE
# ------------------------------------------------------------
# Strength and volume are z-scored within each subfield, so the
# group difference is in SD units and comparable across subfields.

df <- df %>%
  group_by(subfield) %>%
  mutate(
    strength_z = as.numeric(scale(strength)),
    volume_z   = as.numeric(scale(volume))
  ) %>%
  ungroup() %>%
  mutate(
    age_z = as.numeric(scale(age)),
    fd_z  = as.numeric(scale(mirqc_fd_mean))
  )

# Check: CA1 alone should reproduce the paper's result (t = 4.41)
check_model <- lm(strength_z ~ group + age_z + sex + fd_z + volume_z,
                  data = filter(df, subfield == "CA1_left"))
cat("Check - CA1 group t =", round(summary(check_model)$coefficients["groupMDD", "t value"], 2),
    "(paper: 4.41)\n")


# ------------------------------------------------------------
# 3. MIXED MODEL ACROSS THE SIX SUBFIELDS
# ------------------------------------------------------------
# Covariate effects can differ by subfield, as in the separate
# per-subfield models in the paper. Random intercept per participant.

model_formula <- strength_z ~ group * subfield +
  subfield * (age_z + sex + fd_z + volume_z) +
  (1 | subject_id)

model <- lmer(model_formula, data = df)

# How the coefficients map onto group effects (CA1 is the reference level):
#   groupMDD                   = group effect in CA1
#   groupMDD:subfieldCA2_left  = group effect in CA2 minus group effect in CA1
#   (and the same for CA3, CA4, DG and subiculum)

interaction_terms <- paste0("groupMDD:subfield", other_subfields)

# A contrast is a vector of weights on the model coefficients
make_contrast <- function(weights) {
  L <- setNames(rep(0, length(fixef(model))), names(fixef(model)))
  L[names(weights)] <- weights
  L
}

# Estimate, SE, Satterthwaite df, t, 95% CI and p for one contrast
test_contrast <- function(L) {
  res <- contest1D(model, L, confint = TRUE)
  tibble(estimate = res$Estimate, se = res$`Std. Error`, df = res$df, t = res$`t value`,
         ci_low = res$lower, ci_high = res$upper, p = res$`Pr(>|t|)`)
}


# ------------------------------------------------------------
# 4. GROUP EFFECT IN EACH SUBFIELD
# ------------------------------------------------------------

subfield_effects <- list()

for (s in subfields) {
  if (s == "CA1_left") {
    L <- make_contrast(c("groupMDD" = 1))
  } else {
    L <- make_contrast(setNames(c(1, 1), c("groupMDD", paste0("groupMDD:subfield", s))))
  }
  subfield_effects[[s]] <- test_contrast(L) %>% mutate(subfield = s, .before = 1)
}

subfield_effects <- bind_rows(subfield_effects)


# ------------------------------------------------------------
# 5. CA1 vs OTHER SUBFIELDS
# ------------------------------------------------------------

# 5a. Planned contrast: CA1 effect minus the mean effect in the other five subfields
#     = minus the mean of the five interaction terms
L_planned <- make_contrast(setNames(rep(-1 / 5, 5), interaction_terms))
planned <- test_contrast(L_planned) %>% mutate(test = "CA1 vs mean of other subfields", .before = 1)

# 5b. Pairwise: CA1 effect minus the effect in each other subfield
pairwise <- list()
for (s in other_subfields) {
  L <- make_contrast(setNames(-1, paste0("groupMDD:subfield", s)))
  pairwise[[s]] <- test_contrast(L) %>% mutate(test = paste("CA1 vs", s), .before = 1)
}
pairwise <- bind_rows(pairwise)


# ------------------------------------------------------------
# 6. PERMUTATION TEST
# ------------------------------------------------------------
# Group labels are shuffled across participants (all six subfields of a
# participant keep the same label) with covariates fixed, the models are
# refit, and the test statistics are recorded.

# Fast t statistic for a contrast (no Satterthwaite step, so permutations run quickly)
contrast_t <- function(fit, L) {
  b <- fixef(fit)
  V <- as.matrix(vcov(fit))
  sum(L * b) / sqrt(as.numeric(t(L) %*% V %*% L))
}

get_stats <- function(fit) {
  stats <- c(planned = contrast_t(fit, L_planned))
  for (s in other_subfields) {
    stats[paste0("vs_", s)] <- contrast_t(fit, make_contrast(setNames(-1, paste0("groupMDD:subfield", s))))
  }
  stats
}

observed <- get_stats(model)

subjects <- df %>% distinct(subject_id, group)
null_stats <- list()

for (i in 1:n_perm) {
  shuffled <- subjects %>% mutate(group = sample(group))
  
  df_perm  <- df %>% dplyr::select(-group) %>% left_join(shuffled, by = "subject_id")
  
  # lme4::lmer is faster than the lmerTest version and gives the same estimates
  fit_perm <- suppressMessages(lme4::lmer(model_formula, data = df_perm))
  
  null_stats[[i]] <- get_stats(fit_perm)
  if (i %% 500 == 0) cat("Permutation", i, "of", n_perm, "\n")
}

null_stats <- bind_rows(null_stats)

# Two-sided permutation p value: (k + 1) / (N + 1)
perm_p <- function(stat_name) {
  k <- sum(abs(null_stats[[stat_name]]) >= abs(observed[stat_name]))
  (k + 1) / (n_perm + 1)
}


# ------------------------------------------------------------
# 7. RESULTS TABLE
# ------------------------------------------------------------

planned$p_perm  <- perm_p("planned")
pairwise$p_perm <- sapply(paste0("vs_", other_subfields), perm_p)
pairwise$p_fdr <- p.adjust(pairwise$p_perm, method = "fdr")

results <- bind_rows(planned, pairwise)
subfield_effects <- dplyr::select(subfield_effects, subfield, estimate, ci_low, ci_high)   # plotted in Supp. Fig. 5

write.csv(subfield_effects, file.path(out_dir, "subfield_group_effects.csv"), row.names = FALSE)
write.csv(results, file.path(out_dir, "CA1_vs_other_subfields_results.csv"), row.names = FALSE)

print(subfield_effects, width = Inf)
print(results, width = Inf)


# ------------------------------------------------------------
# 8. FIGURE
# ------------------------------------------------------------

plot_df <- subfield_effects %>%
  mutate(
    label  = factor(subfield_labels[match(subfield, subfields)], levels = subfield_labels),
    is_ca1 = subfield == "CA1_left"
  )

p <- ggplot(plot_df, aes(x = label, y = estimate, color = is_ca1)) +
  geom_hline(yintercept = 0, color = "grey60") +
  geom_errorbar(aes(ymin = ci_low, ymax = ci_high), width = 0.15, linewidth = 0.6) +
  geom_point(size = 2.6) +
  scale_color_manual(values = c("TRUE" = "#1F4E9C", "FALSE" = "grey45"), guide = "none") +
  labs(x = NULL, y = "Group difference in strength\n(MDD - HC)") +
  theme_classic(base_size = 11) +
  theme(axis.text = element_text(color = "black"))

print(p)

ggsave(file.path(out_dir, "CA1_vs_other_subfields.png"), p, width = 4.2, height = 3.2, dpi = 300, bg = "white")
ggsave(file.path(out_dir, "CA1_vs_other_subfields.pdf"), p, width = 4.2, height = 3.2, bg = "white")
