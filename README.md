# Subfield-resolved 7 tesla fMRI localizes hippocampal network alterations in major depressive disorder to CA1

Analysis code for Jubeir et al. 

This repository is a record of the analyses in the paper. Participant data are not included, so the scripts show how the results
were produced but do not reproduce them on their own.

## Which script produces which result

| In the paper | Script |
|---|---|
| ROI-to-ROI connectivity matrices | Not included; described in Methods 4.8 |
| Graph metrics for every participant | `01_graph_metrics/01_compute_graph_metrics.py` |
| Group tests of graph metrics: Supp. Tables 4 and 5 | `01_graph_metrics/02_group_permutation_tests.py` |
| Supp. Table 10, Supp. Fig. 5 | `01_graph_metrics/03_CA1_vs_other_subfields.R` |
| Supp. Table 9 (whole hippocampus) | `01_graph_metrics/04_whole_hippocampus_graph_metrics.py`, then `05_whole_hippocampus_group_tests.py` |
| Group tests of edges: Supp. Table 7 | `02_network_and_edge_level/01_edge_permutation_tests.R` |
| Network strength of every subfield | `02_network_and_edge_level/02_network_strength.py` |
| Group tests of network strength: Supp. Table 6 | `02_network_and_edge_level/03_network_strength_group_tests.py` |
| Fig. 2a | `07_figures/fig2a_circos.py` |
| Fig. 2b | `07_figures/fig2b_network_heatmap.py` |
| Fig. 2c | `07_figures/fig2c_graph_metric_violins.R` |
| Covariate table for the seed-to-voxel and long-axis models | `03_seed_to_voxel/01_make_covariate_table.R` |
| Seed-to-voxel maps for every participant | Not included; described in Methods 4.11 |
| Fig. 3, Table 2 (clusters, Harvard-Oxford labels) | `03_seed_to_voxel/02_second_level_group_analysis.py` |
| Fig. 3 (brain rendering) | Not included; drawn from the cluster map written by the script above |
| Table 2 (HCP-MMP labels) | `03_seed_to_voxel/03_label_clusters.py` |
| Voxel-wise CA1 strength and A/P position | Not included; described in Methods 4.12 |
| Supp. Table 12 | `04_CA1_long_axis/01_long_axis_bin_model.R` |
| Fig. 4a | `04_CA1_long_axis/02_fig4a_boxplots.R` |
| Values on the template surface for Fig. 4b-c | `04_CA1_long_axis/03_bins_to_surface.py` |
| Fig. 4b-c | `04_CA1_long_axis/04_fig4bc_hippomaps.py` |
| Supp. Fig. 2 | `05_symptom_associations/01_symptom_correlations.R` |
| Supp. Tables 2, 3 and 11 | `06_structure_and_tsnr/01_structural_group_differences.R` |
| Supp. Table 8 | `06_structure_and_tsnr/02_tsnr_group_comparison.R` |
| Supp. Figs. 1, 3 and 4 | `07_figures/suppfigs_1_3_4.R` |

## Data

Raw data cannot be shared because of participant privacy; see the Data availability statement in the paper.
`data/README.md` lists every input file and the columns the scripts use.
`reference/HCP_to_network.csv` assigns every region to a network. Its cortical assignments come from the Cole-Anticevic
Brain-wide Network Partition and stay under that atlas's own non-commercial license (`reference/CAB-NP_LICENSE.txt`).

## Software

| | Version |
|---|---|
| R | 4.5.1, with ggplot2 (3.5.0 or later), tidyverse, data.table, future.apply, lme4, lmerTest, emmeans, effectsize, ppcor, ggbeeswarm, rstatix, ggpubr, patchwork |
| Python | packages in `requirements.txt` |
| Preprocessing (described in Methods, not included here) | fMRIPrep 23.1.4, FreeSurfer 7.4.1, AFNI 25.0.07, HippUnfold, MRIQC 23.1.0 |

Install the R packages with
`install.packages(c("tidyverse", "data.table", "future.apply", "lme4", "lmerTest", "emmeans", "effectsize", "ppcor", "ggbeeswarm", "rstatix", "ggpubr", "patchwork"))`
and the Python packages with `pip install -r requirements.txt`. No special hardware is needed, but the full permutation tests
were run on a computing cluster.

## Citation

Please cite the paper. The full reference will be added on publication.
