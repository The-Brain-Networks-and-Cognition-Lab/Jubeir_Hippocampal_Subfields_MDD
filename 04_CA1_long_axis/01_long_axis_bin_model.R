# Group differences in left CA1 connectivity strength along the hippocampal long axis
# (Supplementary Table 12; values plotted in Figure 4)
# Positive group effects mean MDD > HC.

library(lme4)
library(lmerTest)

voxel_dir <- "data/voxelwise_strength"
out_dir   <- "results/CA1_long_axis"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

n_bins <- 5
n_perm <- 10000


# ------------------------------------------------------------
# 1. PARTICIPANTS AND COVARIATES
# ------------------------------------------------------------

covariates <- read.delim("results/master_covariates_mdd.tsv")
included   <- read.csv("data/included_subjects_mdd.csv", colClasses = "character")

# Keep the final sample (the participant ID is the part of Subject after "proj")
covariates <- covariates[sub(".*proj", "", covariates$Subject) %in% included$mdcid, ]

subjects <- data.frame(
  subject = covariates$Subject,
  group   = factor(ifelse(covariates$clinical == "HC", "HC", "MDD"), levels = c("HC", "MDD")),
  age     = covariates$age,
  sex     = factor(covariates$gender),
  motion  = covariates$mirqc_fd_mean,
  volume  = covariates$CA1_left_stand_volume
)
subjects$voxel_file <- file.path(voxel_dir, subjects$subject, "CA1_left", "voxel_ap_posFC.txt")
print(table(subjects$group))   # paper: 30 HC, 25 MDD

subjects$age_z    <- as.numeric(scale(subjects$age))
subjects$motion_z <- as.numeric(scale(subjects$motion))
subjects$volume_z <- as.numeric(scale(subjects$volume))


# ------------------------------------------------------------
# 2. LEFT CA1 VOXELS
# ------------------------------------------------------------
# ap = position along the long axis, 0 (anterior) to 1 (posterior)
# fc = sum of positive Fisher z values with all other regions

voxels <- do.call(rbind, lapply(seq_len(nrow(subjects)), function(i) {
  d <- read.table(subjects$voxel_file[i], col.names = c("i", "j", "k", "ap", "fc"))
  data.frame(subject = subjects$subject[i], ap = d$ap, fc = d$fc)
}))

# Voxels at exactly 0 or 1 have no valid long-axis position
voxels <- subset(voxels, is.finite(ap) & is.finite(fc) & ap > 0 & ap < 1)


# ------------------------------------------------------------
# 3. FIVE BINS ALONG THE LONG AXIS
# ------------------------------------------------------------
# Cutoffs are quintiles of all participants' voxels pooled, so they are the same for everyone

cutoffs <- quantile(voxels$ap, probs = seq(0, 1, length.out = n_bins + 1), names = FALSE)
cutoffs[c(1, n_bins + 1)] <- c(0, 1)
voxels$bin <- cut(voxels$ap, breaks = cutoffs, include.lowest = TRUE, labels = FALSE)

# Position of a bin = mean position of all voxels in it
position <- as.numeric(tapply(voxels$ap, voxels$bin, mean))

bin_cutoffs <- data.frame(bin = 1:n_bins, ap_lower = cutoffs[1:n_bins], ap_upper = cutoffs[-1], position = position)

# Strength of a bin = mean across the participant's voxels in it
strength <- aggregate(fc ~ subject + bin, data = voxels, FUN = mean)
n_vox    <- aggregate(fc ~ subject + bin, data = voxels, FUN = length)
names(strength)[3] <- "strength"
names(n_vox)[3]    <- "n_vox"

bins <- merge(merge(strength, n_vox), subset(subjects, select = -voxel_file), by = "subject")
bins <- bins[order(bins$subject, bins$bin), ]

# Centred, so the group effect is the difference at the middle of the axis
bins$axis_position <- position[bins$bin] - mean(position)


# ------------------------------------------------------------
# 4. MIXED MODEL ACROSS BINS (Supplementary Table 12a)
# ------------------------------------------------------------

model_formula <- strength ~ group * axis_position + motion_z + age_z + sex + volume_z +
  (1 + axis_position | subject)

model <- lmer(model_formula, data = bins)

coefs <- coef(summary(model))
ci    <- confint(model, method = "Wald", parm = "beta_")

mixed_model <- data.frame(
  term     = rownames(coefs),
  estimate = coefs[, "Estimate"],
  se       = coefs[, "Std. Error"],
  df       = coefs[, "df"],
  t        = coefs[, "t value"],
  ci_low   = ci[rownames(coefs), 1],
  ci_high  = ci[rownames(coefs), 2],
  p        = coefs[, "Pr(>|t|)"],
  p_perm   = NA
)

# Permutation test: shuffle group labels across participants, so all bins from a participant
# keep the same label, and refit the model
terms_tested <- c("groupMDD", "groupMDD:axis_position")
t_observed   <- coefs[terms_tested, "t value"]
t_null       <- matrix(NA, n_perm, 2)

set.seed(20261104)
for (i in 1:n_perm) {
  shuffled  <- sample(subjects$group)
  bins_perm <- bins
  bins_perm$group <- shuffled[match(bins$subject, subjects$subject)]
  # lme4::lmer is faster than the lmerTest version and gives the same t values
  fit_perm    <- suppressMessages(suppressWarnings(lme4::lmer(model_formula, data = bins_perm)))
  t_null[i, ] <- coef(summary(fit_perm))[terms_tested, "t value"]
}

# Two-sided permutation p value: (k + 1) / (N + 1)
for (j in 1:2) {
  k <- sum(abs(t_null[, j]) >= abs(t_observed[j]))
  mixed_model$p_perm[mixed_model$term == terms_tested[j]] <- (k + 1) / (n_perm + 1)
}


# ------------------------------------------------------------
# 5. GROUP EFFECT WITHIN EACH BIN (Supplementary Table 12b)
# ------------------------------------------------------------

per_bin <- do.call(rbind, lapply(1:n_bins, function(b) {
  fit <- lm(strength ~ group + motion_z + age_z + sex + volume_z, data = bins[bins$bin == b, ])
  s   <- coef(summary(fit))["groupMDD", ]
  ci  <- confint(fit)["groupMDD", ]
  data.frame(bin = b, beta = s[[1]], se = s[[2]], t = s[[3]], df = fit$df.residual,
             ci_low = ci[[1]], ci_high = ci[[2]], p = s[[4]],
             partial_r2 = s[[3]]^2 / (s[[3]]^2 + fit$df.residual))
}))
per_bin$p_fdr <- p.adjust(per_bin$p, method = "BH")   # across the 5 bins

# Number of voxels per bin in each group (Welch t-test)
voxel_counts <- do.call(rbind, lapply(1:n_bins, function(b) {
  test <- t.test(n_vox ~ group, data = bins[bins$bin == b, ])
  data.frame(bin = b, mean_vox_HC = test$estimate[[1]], mean_vox_MDD = test$estimate[[2]], p = test$p.value)
}))


# ------------------------------------------------------------
# 6. SAVE
# ------------------------------------------------------------

write.csv(mixed_model,  file.path(out_dir, "lmm_fixed_effects.csv"),     row.names = FALSE)
write.csv(per_bin,      file.path(out_dir, "per_bin_group_effects.csv"), row.names = FALSE)
write.csv(voxel_counts, file.path(out_dir, "voxel_counts_by_bin.csv"),   row.names = FALSE)
write.csv(bin_cutoffs,  file.path(out_dir, "bin_cutoffs.csv"),           row.names = FALSE)   # used by Figure 4b-c
write.csv(bins,         file.path(out_dir, "bin_strength_long.csv"),     row.names = FALSE)   # used by Figure 4