#!/usr/bin/env python3
# MDD vs HC differences in left CA1 seed-to-voxel connectivity (Figure 3, Table 2)
# Input:  data/seed_maps/, results/master_covariates_mdd.tsv, data/included_subjects_mdd.csv
# Output: results/seed_to_voxel/CA1_left/
# Two-sided, 10,000 permutations; cluster-forming p < 0.001, cluster-level FWE p < 0.05

from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

from nilearn import datasets
from nilearn.image import math_img, load_img, resample_to_img
from nilearn.glm.second_level import non_parametric_inference
from nilearn.reporting import get_clusters_table

SEED = "CA1_left"                     
MAPS_ROOT = Path("data/seed_maps")
RESULT_DIR = Path("results/seed_to_voxel") / SEED
COVARIATES = Path("results/master_covariates_mdd.tsv")
INCLUDED = Path("data/included_subjects_mdd.csv")

N_PERM = 10000
N_JOBS = 64                            # parallel jobs (speed only), originally run on HPC
CLUSTER_FORMING_P = 0.001
FWER_ALPHA = 0.05


# =========================================================
# Atlas and statistic lookups at a peak coordinate
# =========================================================
def world_to_ijk(img, x, y, z):
    """Convert MNI/world coords to nearest voxel indices."""
    i, j, k = nib.affines.apply_affine(np.linalg.inv(img.affine), [x, y, z])
    return int(round(i)), int(round(j)), int(round(k))


def get_stat_at_coord(img, x, y, z):
    data = np.squeeze(img.get_fdata())
    i, j, k = world_to_ijk(img, x, y, z)
    if 0 <= i < data.shape[0] and 0 <= j < data.shape[1] and 0 <= k < data.shape[2]:
        return float(data[i, j, k])
    return np.nan


def harvard_oxford_label(x, y, z, atlas_img, labels):
    """Harvard-Oxford label at a coordinate ('None' outside the atlas)."""
    data = np.squeeze(atlas_img.get_fdata())
    i, j, k = world_to_ijk(atlas_img, x, y, z)
    if not (0 <= i < data.shape[0] and 0 <= j < data.shape[1] and 0 <= k < data.shape[2]):
        return "Out of bounds"
    val = int(round(data[i, j, k]))    # round: float-stored labels can be 4.9999 instead of 5
    if val == 0:
        return "None"
    if val >= len(labels):
        return "Unknown"
    label = labels[val]
    if isinstance(label, bytes):
        label = label.decode("utf-8")
    return str(label).strip() or "Unknown"


# =========================================================
# Main
# =========================================================
def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    ho_cort = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm")
    ho_sub = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm")
    ho_cort_img, ho_sub_img = load_img(ho_cort.maps), load_img(ho_sub.maps)

    # Final sample; IDs are matched on the number after 'proj'
    df = pd.read_csv(COVARIATES, sep="\t")
    included = pd.read_csv(INCLUDED, dtype=str)["mdcid"].str.strip()
    df = df[df["Subject"].str.split("proj").str[-1].isin(included)].copy()
    vol_col = f"{SEED}_stand_volume"
    df = df.dropna(subset=["Subject", "clinical", "age", "gender", vol_col, "mirqc_fd_mean"]).copy()
    print(f"Number of subjects: {df['Subject'].nunique()}")

    # Design: intercept, group, and the mean-centered continuous covariates
    df["intercept"] = 1.0
    df["clinical_patient"] = df["clinical"].astype(str).str.lower().str.strip().map({"hc": 0, "clinical": 1}).astype(np.int32)
    df["age_c"] = df["age"] - df["age"].mean()
    df["gender_male"] = df["gender"].map({1: 1, 2: 0, "1": 1, "2": 0, "male": 1, "female": 0}).astype(np.int32)
    df["subfield_vol_mean_c"] = df[vol_col] - df[vol_col].mean()
    df["fd_mean_c"] = df["mirqc_fd_mean"] - df["mirqc_fd_mean"].mean()

    img_paths = [str(MAPS_ROOT / s / "rsfc_nocensor" / f"{s}_{SEED}_rsfc_z_MNI.nii.gz") for s in df["Subject"].astype(str)]
    missing = [p for p in img_paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} seed maps not found, e.g. {missing[0]}")
    design_matrix = df[["intercept", "clinical_patient", "age_c", "gender_male", "subfield_vol_mean_c",
                        "fd_mean_c"]].reset_index(drop=True)

    # MNI152 brain mask on the grid of the seed maps
    sample_img = load_img(img_paths[0])
    mask = resample_to_img(source_img=datasets.load_mni152_brain_mask(), target_img=sample_img, interpolation="nearest")
    voxel_volume_mm3 = np.prod(sample_img.header.get_zooms()[:3])

    print("Running permutation inference...")
    perm_outputs = non_parametric_inference(
        second_level_input=img_paths,
        design_matrix=design_matrix,
        second_level_contrast="clinical_patient",
        mask=mask,
        n_perm=N_PERM,
        n_jobs=N_JOBS,
        random_state=42,
        two_sided_test=True,          # MDD > HC and HC > MDD
        threshold=CLUSTER_FORMING_P,  # cluster-forming threshold (p)
        tfce=False,
        verbose=0,
    )
    logp_cluster = perm_outputs["logp_max_size"]     # -log10 cluster-level FWE p (cluster size)
    t_map = perm_outputs["t"]

    # t map restricted to clusters with FWE p < 0.05
    cluster_tmap = math_img(f"img_t * (img_p >= {-np.log10(FWER_ALPHA)})", img_t=t_map, img_p=logp_cluster)
    cluster_tmap.to_filename(str(RESULT_DIR / f"{SEED}_perm_cluster_p05_tmap.nii.gz"))

    clusters = get_clusters_table(stat_img=cluster_tmap, stat_threshold=0.0001, cluster_threshold=0,
                                  two_sided=True, return_label_maps=False)
    cluster_csv = RESULT_DIR / f"{SEED}_perm_cluster_p05_table_labeled.csv"
    if clusters.empty:
        print("No clusters survived.")
        clusters.to_csv(cluster_csv, index=False)
        return

    size_col = next(c for c in ["Cluster Size (voxels)", "Cluster Size (mm3)", "Cluster Size (mm³)", "Size"]
                    if c in clusters.columns)
    peak_t, fwe_p, ho = [], [], []
    for _, row in clusters.iterrows():
        x, y, z = row["X"], row["Y"], row["Z"]
        peak_t.append(round(row["Peak Stat"], 3))
        fwe_p.append(10 ** (-get_stat_at_coord(logp_cluster, x, y, z)))
        anat = harvard_oxford_label(x, y, z, ho_cort_img, ho_cort.labels)
        if anat == "None":
            anat = harvard_oxford_label(x, y, z, ho_sub_img, ho_sub.labels)
        ho.append(anat)

    clusters["Peak_T_Stat"] = peak_t
    clusters["FWER_P_Val"] = fwe_p
    clusters["Direction"] = ["Patient > Control" if t > 0 else "Control > Patient" for t in peak_t]
    size = pd.to_numeric(clusters[size_col], errors="coerce")
    clusters["Cluster_Size_mm3"] = size if size_col == "Cluster Size (mm3)" else size * voxel_volume_mm3
    clusters["Harvard_Oxford"] = ho
    cols = ["Cluster ID", "X", "Y", "Z", "Cluster_Size_mm3", "Peak_T_Stat", "Direction", "FWER_P_Val", "Harvard_Oxford"]
    clusters = clusters[[c for c in cols if c in clusters.columns]]
    clusters.to_csv(cluster_csv, index=False)
    print(clusters.to_string(index=False))
    print(f"Found {len(clusters)} rows (clusters and sub-peaks). Saved to {cluster_csv}")


if __name__ == "__main__":
    main()
