# Covariate table for the seed-to-voxel and long-axis models
# Input:  data/clinical_all.csv, data/included_subjects_mdd.csv
# Output: results/master_covariates_mdd.tsv

included <- read.csv("data/included_subjects_mdd.csv", colClasses = "character")   # final sample: 25 MDD, 30 HC

merged <- read.csv("data/clinical_all.csv")
merged <- merged[as.character(merged$mdcid) %in% included$mdcid, ]

subfield_names <-  c("CA1_left", "CA1_right", "CA2_left", "CA2_right", 
                     "CA3_left", "CA3_right",
                     "CA4_left",  "CA4_right","DG_left",  "DG_right",
                     "subiculum_left","subiculum_right")  
vol_cols <- paste0(subfield_names, "_stand_volume")
merged$Subject <- merged$Subject.x

tsv_subset <- merged[, c("Subject", "clinical", "mirqc_fd_mean", "age", "gender", vol_cols)]
dir.create("results", showWarnings = FALSE)
write.table(tsv_subset, 
            file = "results/master_covariates_mdd.tsv", 
            sep = "\t", 
            row.names = FALSE, 
            quote = FALSE)
