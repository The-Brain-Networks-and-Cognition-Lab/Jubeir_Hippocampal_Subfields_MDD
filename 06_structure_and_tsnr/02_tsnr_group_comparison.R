# Group differences in tSNR for each subfield (Supplementary Table 8)
# Input:  data/group_ROI_tSNR.csv, data/included_subjects_mdd.csv, data/clinical_mdd_hc.csv
# Output: results/SuppTable8_tsnr_group_tests.csv
# Welch t-tests; positive t means higher tSNR in HC

library(tidyverse)

# ------------------------------------------------------------
# 1. tSNR per participant and subfield (final sample only)
# ------------------------------------------------------------
# Participant ID = the number after "proj" in the subject label, e.g. "sub-dac0000proj000" -> "000"
df <- read.csv("data/group_ROI_tSNR.csv", stringsAsFactors = FALSE) %>%
  mutate(subject = str_trim(str_extract(as.character(subject), "(?<=proj)\\d+")))

included <- read.csv("data/included_subjects_mdd.csv", colClasses = "character") %>%
  mutate(mdcid = str_trim(mdcid))
missing_ids <- setdiff(included$mdcid, df$subject)
if (length(missing_ids) > 0) stop("Included participants with no tSNR data: ", paste(missing_ids, collapse = ", "))
df <- filter(df, subject %in% included$mdcid)

# Diagnostic group from the clinical file
clinical <- read.csv("data/clinical_mdd_hc.csv", colClasses = c(mdcid = "character")) %>%
  transmute(subject = str_trim(mdcid),
            clinical_status = factor(if_else(clinical == "HC", "Control", "Clinical"), levels = c("Control", "Clinical")))
df <- inner_join(df, clinical, by = "subject")
cat("Participants:", nrow(df), "\n")
print(table(df$clinical_status))

# ------------------------------------------------------------
# 2. Long format: one row per participant, hemisphere and subfield
# ------------------------------------------------------------
tsnr_long <- df %>%
  rename(
    subiculum_left  = Mean_10001, CA1_left  = Mean_10002, CA2_left  = Mean_10003,
    CA3_left        = Mean_10004, CA4_left  = Mean_10005, DG_left   = Mean_10006,
    subiculum_right = Mean_20001, CA1_right = Mean_20002, CA2_right = Mean_20003,
    CA3_right       = Mean_20004, CA4_right = Mean_20005, DG_right  = Mean_20006
  ) %>%
  pivot_longer(cols = c(subiculum_left, CA1_left, CA2_left, CA3_left, CA4_left, DG_left,
                        subiculum_right, CA1_right, CA2_right, CA3_right, CA4_right, DG_right),
               names_to = c("subfield", "hemisphere"), names_sep = "_", values_to = "tSNR") %>%
  mutate(subfield   = factor(subfield, levels = c("subiculum", "CA1", "CA2", "CA3", "CA4", "DG")),
         hemisphere = factor(hemisphere, levels = c("left", "right")),
         tSNR       = as.numeric(tSNR))

# Participants with inadequate right hippocampal segmentation: right hemisphere removed, left kept
exclusions <- read.csv("data/participant_exclusions.csv", colClasses = "character")
right_exclude <- exclusions$mdcid[exclusions$scope == "right_hippocampus"]
tsnr_analysis <- filter(tsnr_long, !(subject %in% right_exclude & hemisphere == "right"))
if (any(is.na(tsnr_analysis$tSNR))) stop("Missing tSNR values")

# ------------------------------------------------------------
# 3. Welch t-test (R's default) for each subfield, separately by hemisphere
#    t is Control minus Clinical: positive = higher tSNR in HC
# ------------------------------------------------------------
tsnr_group_tests <- tsnr_analysis %>%
  group_by(hemisphere, subfield) %>%
  group_modify(~ {
    test <- t.test(tSNR ~ clinical_status, data = .x)
    tibble(n_hc  = sum(.x$clinical_status == "Control"),
           n_mdd = sum(.x$clinical_status == "Clinical"),
           t = unname(test$statistic), df = unname(test$parameter), p = test$p.value)
  }) %>%
  ungroup()

print(tsnr_group_tests)
dir.create("results", showWarnings = FALSE)
write.csv(tsnr_group_tests, "results/SuppTable8_tsnr_group_tests.csv", row.names = FALSE)
