# HCP-MMP region name for each significant cluster (Table 2)
# Input:  cluster table from 02_second_level_group_analysis.py, HCP-MMP atlas in data/atlases/
# Output: results/seed_to_voxel/CA1_left/CA1_left_clusters_HCP.csv
# Peaks just outside a region get the nearest one within 3 mm
import os
import re
import numpy as np
import pandas as pd
import nibabel as nib


# ------------------------------------------------------------
# 0. SETTINGS
# ------------------------------------------------------------

base_dir = "results/seed_to_voxel/CA1_left"
cluster_csv = os.path.join(base_dir, "CA1_left_perm_cluster_p05_table_labeled.csv")
output_csv = os.path.join(base_dir, "CA1_left_clusters_HCP.csv")

hcp_dir = "data/atlases"
hcp_nii_path = os.path.join(hcp_dir, "HCP-MMP1_on_MNI152_ICBM2009a_nlin_hd.nii.gz")
hcp_txt_path = os.path.join(hcp_dir, "HCP-MMP1_on_MNI152_ICBM2009a_nlin.txt")

max_dist_mm = 3.0   # search radius when a peak falls just outside a parcel


# ------------------------------------------------------------
# 1. LOAD CLUSTER PEAKS
# ------------------------------------------------------------

df = pd.read_csv(cluster_csv)

def find_column(names):
    for c in df.columns:
        if c.upper() in names:
            return c
    raise ValueError(f"No column named any of {names} in {cluster_csv}")

x_col = find_column(["X", "MNI_X", "X(MM)"])
y_col = find_column(["Y", "MNI_Y", "Y(MM)"])
z_col = find_column(["Z", "MNI_Z", "Z(MM)"])


# ------------------------------------------------------------
# 2. SHARED FUNCTIONS
# ------------------------------------------------------------

def load_atlas(path):
    img = nib.load(path)
    # Round before converting: label volumes saved as floats can store 5 as 4.9999995,
    # and astype(int) alone would truncate it to 4 (every parcel one too low).
    data = np.rint(np.asarray(img.dataobj)).astype(int)
    inv_affine = np.linalg.inv(img.affine)
    vox_size = np.abs(np.diag(img.affine)[:3])
    return data, inv_affine, vox_size


def mni_to_voxel(x, y, z, inv_affine):
    return np.round(inv_affine @ np.array([x, y, z, 1.0]))[:3].astype(int)


def query_atlas(data, inv_affine, vox_size, x, y, z):
    """Atlas value at an MNI coordinate; if it is 0, the nearest labeled voxel within max_dist_mm.
    Returns (value, distance in mm). Value 0 means nothing found."""
    i, j, k = mni_to_voxel(x, y, z, inv_affine)
    if not (0 <= i < data.shape[0] and 0 <= j < data.shape[1] and 0 <= k < data.shape[2]):
        return 0, np.nan

    if data[i, j, k] != 0:
        return data[i, j, k], 0.0

    r = int(np.ceil(max_dist_mm / np.mean(vox_size)))
    i0, j0, k0 = max(0, i - r), max(0, j - r), max(0, k - r)
    box = data[i0:i + r + 1, j0:j + r + 1, k0:k + r + 1]
    labeled = np.argwhere(box != 0)
    if len(labeled) == 0:
        return 0, np.nan

    labeled += np.array([i0, j0, k0])
    dist = np.sqrt((((labeled - np.array([i, j, k])) * vox_size) ** 2).sum(axis=1))
    nearest = np.argmin(dist)
    if dist[nearest] > max_dist_mm:
        return 0, np.nan
    return data[tuple(labeled[nearest])], round(float(dist[nearest]), 2)


# ------------------------------------------------------------
# 3. HCP-MMP (volumetric)
# ------------------------------------------------------------

print("Loading HCP-MMP atlas ...")
hcp_data, hcp_inv, hcp_vox = load_atlas(hcp_nii_path)

# Parcel names without hemisphere, e.g. "L_V1_ROI" -> "V1".
# The lookup file may have "ID NAME" lines or names only (numbered from 1).
hcp_names = {}
with open(hcp_txt_path) as f:
    lines = [line.strip() for line in f if line.strip()]
for n, line in enumerate(lines, start=1):
    parts = line.split(maxsplit=1)
    if len(parts) == 2 and parts[0].isdigit():
        parcel_id, name = int(parts[0]), parts[1]
    else:
        parcel_id, name = n, line
    name = re.sub(r"^[LR]_", "", name)
    name = re.sub(r"_ROI$", "", name)
    hcp_names[parcel_id] = name

# How the volume codes the right hemisphere: 181-360, 1001-1180, or the same 1-180 as the left
max_value = hcp_data.max()
if max_value > 1000:
    right_start = 1000
elif max_value > 180:
    right_start = 180
else:
    right_start = None          # both hemispheres use 1-180; hemisphere comes from the x coordinate
print("Largest value in HCP-MMP volume:", max_value)


def hcp_label(value, x, id_offset):
    if value == 0:
        return "Outside atlas"
    if right_start is not None and value > right_start:
        hemi, parcel = "R", value - right_start
    else:
        parcel = value
        if right_start is None:
            hemi = "R" if x > 0 else "L"
        else:
            hemi = "L"
    return f"{hemi}_{hcp_names.get(parcel + id_offset, '?')}"


# Check the lookup against known locations before labeling anything.
# id_offset 0 = file numbers match atlas values; +1 / -1 = file numbering is shifted by one.
checks = [((-8, -90, 4), "L_V1"), ((8, -90, 4), "R_V1"),
          ((-38, -24, 58), "L_4"), ((38, -24, 58), "R_4")]

passing = []
for id_offset in (0, 1, -1):
    labels = [hcp_label(query_atlas(hcp_data, hcp_inv, hcp_vox, *xyz)[0], xyz[0], id_offset) for xyz, _ in checks]
    print(f"  offset {id_offset:+d}:", ", ".join(f"{exp} -> {got}" for (_, exp), got in zip(checks, labels)))
    if all(got == exp for (_, exp), got in zip(checks, labels)):
        passing.append(id_offset)

if len(passing) != 1:
    raise SystemExit("HCP-MMP lookup check failed: the label file does not line up with the atlas volume. "
                     "Send the first lines of the .txt file and the output above.")

hcp_id_offset = passing[0]
if hcp_id_offset == 0:
    print("HCP-MMP lookup check passed: label file numbers match the atlas values.")
else:
    print(f"NOTE: the label file numbering is shifted by {hcp_id_offset:+d} relative to the atlas values; "
          "corrected for here. Labels made with the unshifted file are off by one parcel.")


# ------------------------------------------------------------
# 4. LABEL EACH CLUSTER PEAK
# ------------------------------------------------------------

rows = []
for _, row in df.iterrows():
    x, y, z = row[x_col], row[y_col], row[z_col]

    h_val, h_dist = query_atlas(hcp_data, hcp_inv, hcp_vox, x, y, z)

    rows.append({
        "HCP_MMP_label": hcp_label(h_val, x, hcp_id_offset),
        "HCP_dist_mm": h_dist,
    })

df = pd.concat([df, pd.DataFrame(rows, index=df.index)], axis=1)


# ------------------------------------------------------------
# 5. SAVE
# ------------------------------------------------------------

df.to_csv(output_csv, index=False)

print("\n=== Cluster peak labels ===")
print(df[[x_col, y_col, z_col, "HCP_MMP_label", "HCP_dist_mm"]].to_string(index=False))
print(f"\nSaved to: {output_csv}")
