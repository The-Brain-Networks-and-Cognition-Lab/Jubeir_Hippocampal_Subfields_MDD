#!/usr/bin/env python3
# Figure 2a: significant edges and subfield graph metrics on a circular plot
# Input:  results/edge_level/, results/graph_metrics_group_tests/, reference/HCP_to_network.csv
# Output: results/figures/Fig2a_circos.pdf and .png
# Draws edges with p_fdr_global < 0.05; * marks graph metrics with FDR-corrected p < 0.05
# Color is the t statistic (positive = MDD > HC); the color bar is saved by the Figure 2b script
import re
from pathlib import Path
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from pycirclize import Circos

MAPPING_CSV = "reference/HCP_to_network.csv"
EDGES_CSV = "results/edge_level/edge_permutation_results.csv"
METRICS_CSV = "results/graph_metrics_group_tests/zero_negative/permutation_group_results_long.csv"

EDGE_FDR_COL = "p_fdr_global"   # FDR across all unique edges
EDGE_FDR_ALPHA = 0.05
COLOR_LIMIT = 6   # colors run from t = -6 to 6; keep the same number in the Fig. 2b script
OUTPUT = "results/figures/Fig2a_circos.png"

# Print sizes for a full-width (183 mm) figure, with the PDF placed at 100%
RING_MM = 62      # diameter of the network ring
SUBFIELD_PT = 7   # subfield names (bold)
NETWORK_PT = 6    # network abbreviations
METRIC_PT = 5.5   # graph metric names
STAR_PT = 11
LR_PT = 6.5       # L and R

# Layout: distances from the center (0-100) and gaps in degrees
NETWORK_R = (56, 61)       # network ring
SUBFIELD_R = (58, 92)      # subfield ring
SUBFIELD_WIDTH = 9         # width of each subfield (one region = 1)
GAP_BELOW_SUBFIELDS = 10   # gap between the subfields and the networks
BAND_GAP = 1.5             # space on each side of a band where it leaves its subfield

# In the map but not part of the analysis: six hippocampal parcels and the whole hippocampus from HCP MMP1 that were not included
NOT_ANALYZED = ["L_H_ROI", "L_PreS_ROI", "L_ProS_ROI", "Left.Hippocampus",
                "R_H_ROI", "R_PreS_ROI", "R_ProS_ROI", "Right.Hippocampus"]

# Network abbreviations (defined in the figure legend)
NETWORK_ABBREVIATIONS = {
    "visual1": "VIS1",
    "visual2": "VIS2",
    "somatomotor": "SMN",
    "cingulo-opercular": "CON",
    "dorsal-attention": "DAN",
    "language": "LAN",
    "frontoparietal": "FPN",
    "auditory": "AUD",
    "posterior-multimodal": "PMM",
    "default": "DMN",
    "orbito-affective": "ORA",
    "ventral-multimodal": "VMM",
    "subcortical": "SUB",
}

# Names shown next to the rows of the subfield ring
METRIC_NAMES = {
    "strength": "Strength",
    "clustering_coefficient": "Clust. Coef.",
    "closeness_centrality": "Close. Cent.",
    "betweenness_centrality": "Btw. Cent.",
    "participation_coefficient": "Part. Coef.",
    "eigenvector_centrality": "Eigen. Cent.",
}

plt.rcParams["font.family"] = "Arial"
plt.rcParams["pdf.fonttype"] = 42   # keep text as text in the PDF

# ------------------------------------------------------------
# 1. Load Data & Filter (Ensuring Subcortical Network Inclusion)
# ------------------------------------------------------------
map_df = pd.read_csv(MAPPING_CSV)
edges_df = pd.read_csv(EDGES_CSV)
metrics_df = pd.read_csv(METRICS_CSV)

map_df["network"] = map_df["network"].astype(str).str.strip()
map_df["ROI.name"] = map_df["ROI.name"].fillna("").astype(str).str.strip()

# Standardize column names in metrics_df
col_map = {}
for c in metrics_df.columns:
    c_lower = c.strip().lower()
    if c_lower in ["roi", "roi_mapped", "roi.name"]:
        col_map[c] = "roi"
    elif c_lower in ["metric", "graph_metric"]:
        col_map[c] = "metric"
    elif c_lower in ["t", "t_stat", "t_value", "tstat"]:
        col_map[c] = "t"
    elif c_lower in ["pfdr", "pfdr_all", "p_perm_fdr", "p_fdr", "fdr"]:
        col_map[c] = "Pfdr"

metrics_df.rename(columns=col_map, inplace=True)

# Comprehensive hemisphere detection for Cortical & Subcortical ROIs
def detect_hemi(row):
    for col in ["hemi", "hemisphere", "Hemi", "Hemisphere"]:
        if col in row and pd.notna(row[col]):
            val = str(row[col]).strip().upper()
            if val in ["L", "R"]:
                return val
            if val.startswith("LEFT") or val.startswith("LH"):
                return "L"
            if val.startswith("RIGHT") or val.startswith("RH"):
                return "R"

    roi = str(row.get("ROI.name", "")).strip()
    roi_lower = roi.lower()

    if (
        roi.startswith("L_")
        or roi.startswith("L-")
        or roi_lower.startswith("left")
        or roi_lower.startswith("lh_")
        or roi_lower.startswith("ctx_lh")
    ):
        return "L"
    if (
        roi.startswith("R_")
        or roi.startswith("R-")
        or roi_lower.startswith("right")
        or roi_lower.startswith("rh_")
        or roi_lower.startswith("ctx_rh")
    ):
        return "R"
    if (
        roi_lower.endswith("_l")
        or roi_lower.endswith("-l")
        or roi_lower.endswith("_left")
        or roi_lower.endswith("_lh")
    ):
        return "L"
    if (
        roi_lower.endswith("_r")
        or roi_lower.endswith("-r")
        or roi_lower.endswith("_right")
        or roi_lower.endswith("_rh")
    ):
        return "R"

    return "L" if "lh" in roi_lower or "left" in roi_lower else ("R" if "rh" in roi_lower or "right" in roi_lower else "L")

# Keep ALL mapped regions (Cortical + Subcortical), excluding hippocampal subfield entries
hcp = map_df[
    ~map_df["network"].str.lower().isin(["subfield","hippocampus", "subfields", "nan", "none", ""])
].copy()
hcp = hcp[hcp["ROI.name"] != ""].copy()
hcp = hcp[~hcp["ROI.name"].isin(NOT_ANALYZED)].copy()
hcp["hemi"] = hcp.apply(detect_hemi, axis=1)
hcp["roi"] = hcp["ROI.name"]

# Standardize network names (Title Case)
hcp["network"] = hcp["network"].str.title()

# Preserve network ordering (including Subcortical)
network_order = list(dict.fromkeys(hcp["network"].tolist()))
network_rank = {n: i for i, n in enumerate(network_order)}

# ------------------------------------------------------------
# 2. Significant Edges & Subfield List
# ------------------------------------------------------------
if EDGE_FDR_COL not in edges_df.columns:
    raise ValueError(f"{EDGE_FDR_COL!r} not found. Available: {list(edges_df.columns)}")

sig_edges = edges_df[edges_df[EDGE_FDR_COL] <= EDGE_FDR_ALPHA].copy()
sig_edges["subfield"] = sig_edges["subfield"].astype(str).str.strip()
sig_edges["connected_roi"] = sig_edges["connected_roi"].astype(str).str.strip()

# Match edges to mapped regions
# R writes "-" in region names as "." (L_a9-46v becomes L_a9.46v), so treat the two as the same
name_in_map = {r.replace("-", "."): r for r in hcp["roi"]}
sig_edges["connected_roi"] = sig_edges["connected_roi"].map(lambda r: name_in_map.get(r.replace("-", "."), r))
valid_hcp = set(hcp["roi"])
not_drawn = sig_edges.loc[~sig_edges["connected_roi"].isin(valid_hcp), "connected_roi"].tolist()
sig_edges = sig_edges[sig_edges["connected_roi"].isin(valid_hcp)].copy()
print(f"Edges drawn: {len(sig_edges)}; not found in the map: {not_drawn}")   # paper: 77 edges

# Collect subfields
subfield_candidates = (
    edges_df["subfield"].dropna().astype(str).str.strip().tolist()
    + metrics_df["roi"].dropna().astype(str).str.strip().tolist()
)
subfields = list(dict.fromkeys(subfield_candidates))

def subfield_hemi_func(x):
    x = str(x).lower()
    if x.endswith("_left") or x.startswith("left") or "_lh" in x:
        return "L"
    if x.endswith("_right") or x.startswith("right") or "_rh" in x:
        return "R"
    return "?"

subfield_hemi = {s: subfield_hemi_func(s) for s in subfields}

def get_base_subfield_name(s):
    """Strips hemisphere prefixes/suffixes for consistent ordering across L and R."""
    clean = re.sub(r"_(left|right)$", "", s, flags=re.I)
    clean = re.sub(r"^(left|right)_", "", clean, flags=re.I)
    clean = re.sub(r"^(lh|rh)_", "", clean, flags=re.I)
    clean = re.sub(r"_(lh|rh)$", "", clean, flags=re.I)
    return clean.lower()

# ------------------------------------------------------------
# 3. Order Sectors (Symmetric Circle Layout)
# ------------------------------------------------------------
rh = hcp[hcp["hemi"] == "R"].copy()
rh["net_rank"] = rh["network"].map(network_rank)
num_col = "num" if "num" in rh.columns else "roi"
rh = rh.sort_values(["net_rank", num_col, "roi"])

lh = hcp[hcp["hemi"] == "L"].copy()
lh["net_rank"] = lh["network"].map(network_rank)
lh = lh.sort_values(["net_rank", num_col, "roi"], ascending=[False, False, False])

# Sort subfields by clean base name to ensure matching sequence on L and R sides
rh_sub = sorted([s for s in subfields if subfield_hemi[s] == "R"], key=get_base_subfield_name)

# Reverse left subfield order so layout mirrors the right side symmetrically across the vertical axis
lh_sub = sorted([s for s in subfields if subfield_hemi[s] == "L"], key=get_base_subfield_name, reverse=True)

other_sub = [s for s in subfields if subfield_hemi[s] not in ("L", "R")]
other_hcp = hcp[~hcp["hemi"].isin(["L", "R"])]["roi"].tolist()

ordered_rois = rh_sub + rh["roi"].tolist() + other_hcp + other_sub + lh["roi"].tolist() + lh_sub

roi_to_network = dict(zip(hcp["roi"], hcp["network"]))
for s in subfields:
    roi_to_network[s] = "subfield"

roi_to_hemi = dict(zip(hcp["roi"], hcp["hemi"]))
roi_to_hemi.update(subfield_hemi)

sector_sizes = {r: (SUBFIELD_WIDTH if r in subfields else 1.0) for r in ordered_rois}

spaces = []

for i, cur in enumerate(ordered_rois):
    nxt = ordered_rois[(i + 1) % len(ordered_rois)]

    curr_hemi = roi_to_hemi.get(cur)
    next_hemi = roi_to_hemi.get(nxt)

    curr_net = roi_to_network.get(cur)
    next_net = roi_to_network.get(nxt)

    same_block = (
        curr_net == next_net
        and curr_hemi == next_hemi
    )

    # LARGE GAP between right and left subfields at top
    if (
        cur in subfields
        and nxt in subfields
        and curr_hemi != next_hemi
    ):
        spaces.append(12.0)

    elif same_block:
        spaces.append(0.12)

    # Gap between the subfields and the networks
    elif "subfield" in (curr_net, next_net):
        spaces.append(GAP_BELOW_SUBFIELDS)

    else:
        spaces.append(2.8)

# ------------------------------------------------------------
# 4. Color Normalization
# ------------------------------------------------------------
networks = network_order
network_cmap = mpl.colormaps["tab20"]

# Map range to 0.0 – 0.85 to skip the gray colors at the end (indices 18–19)
max_idx = max(1, len(networks) - 1)
net_color_map = {
    n: network_cmap(0.85 * (i / max_idx))
    for i, n in enumerate(networks)
}
net_color_map["subfield"] = (0.82, 0.82, 0.82, 1.0)

edge_t = sig_edges["t_stat"].dropna().tolist() if "t_stat" in sig_edges.columns else []
metric_t = metrics_df["t"].dropna().tolist() if "t" in metrics_df.columns else []
all_t_stats = edge_t + metric_t

largest_t = max(abs(t) for t in all_t_stats)
if largest_t > COLOR_LIMIT:
    print(f"WARNING: largest |t| is {largest_t:.2f}; values beyond {COLOR_LIMIT} get the darkest color")

norm_global = Normalize(vmin=-COLOR_LIMIT, vmax=COLOR_LIMIT)
t_stat_cmap = mpl.colormaps["RdBu_r"]

unique_metrics = list(dict.fromkeys(metrics_df["metric"].dropna().astype(str)))

# ------------------------------------------------------------
# 5. Build Circle & Tracks
# ------------------------------------------------------------
circos = Circos(
    sectors=sector_sizes,
    space=spaces,
    start=10,
)

r_min, r_max = SUBFIELD_R
mm_per_r = RING_MM / 2 / NETWORK_R[1]
num_metrics = max(1, len(unique_metrics))
track_thickness = (r_max - r_min) / num_metrics

for sector in circos.sectors:
    roi = sector.name
    net = roi_to_network.get(roi, "subfield")
    fc = net_color_map.get(net, (0.85, 0.85, 0.85, 1.0))

    if roi in subfields:
        roi_metrics = metrics_df[metrics_df["roi"] == roi]

        for idx, metric_name in enumerate(unique_metrics):
            m_data = roi_metrics[roi_metrics["metric"] == metric_name]

            b_bot = r_min + (idx * track_thickness)
            b_top = b_bot + track_thickness

            metric_track = sector.add_track((b_bot, b_top))

            if not m_data.empty:
                t_val = m_data["t"].values[0] if "t" in m_data.columns else 0.0
                pfdr_val = m_data["Pfdr"].values[0] if "Pfdr" in m_data.columns else 1.0
                
                box_color = t_stat_cmap(norm_global(t_val))

                if pfdr_val <= 0.05:
                    metric_track.axis(fc=box_color, ec="white", lw=0.3)
                    # "*" sits high in its line, so place it a little below the middle of the cell
                    r_mid = b_bot + track_thickness / 2 - 0.3 * STAR_PT * 0.353 / mm_per_r
                    metric_track.text("*", r=r_mid, size=STAR_PT, color="black", weight="bold", va="center", ha="center")
                else:
                    metric_track.axis(fc=box_color, ec="white", lw=0.3)
            else:
                metric_track.axis(fc="#F5F5F5", ec="white", lw=0.3)

        clean = re.sub(r"_(left|right)$", "", roi, flags=re.I)
        clean = re.sub(r"^(left|right)_", "", clean, flags=re.I)
        clean = re.sub(r"^subiculum$", "Sub", clean, flags=re.I)
        sector.text(clean, r=r_max + 2, orientation="vertical",
                    size=SUBFIELD_PT, weight="bold", va="bottom", ha="center")

    else:
        box = sector.add_track(NETWORK_R)
        box.axis(fc=fc, ec="white", lw=0.25)

# ------------------------------------------------------------
# 6. Network Block Labels
# ------------------------------------------------------------
runs = []
start = 0
for i in range(1, len(ordered_rois) + 1):
    boundary = (
        i == len(ordered_rois)
        or roi_to_network[ordered_rois[i]] != roi_to_network[ordered_rois[start]]
        or roi_to_hemi[ordered_rois[i]] != roi_to_hemi[ordered_rois[start]]
    )
    if boundary:
        runs.append((start, i - 1))
        start = i

for a, b in runs:
    block = ordered_rois[a:b+1]
    net = roi_to_network[block[0]]
    if net == "subfield":
        continue
    mid_roi = block[len(block)//2]
    
    circos.get_sector(mid_roi).text(
        NETWORK_ABBREVIATIONS[net.lower()], r=NETWORK_R[1] + 2, orientation="vertical",
        size=NETWORK_PT, va="bottom", ha="center"
    )

# ------------------------------------------------------------
# 7. Significant Edge Ribbons
# ------------------------------------------------------------
valid_sectors = set(ordered_rois)
# One band starts under its subfield and narrows to the region it connects to.
# A subfield's only band goes on top with a white border, so it stands out from the bands beside it.
n_edges = sig_edges["subfield"].map(sig_edges["subfield"].value_counts())
single_bands = []
for _, row in sig_edges.iterrows():
    source = row["subfield"]
    target = row["connected_roi"]
    if source not in valid_sectors or target not in valid_sectors:
        continue

    band = dict(
        sector_region1=(source, BAND_GAP, sector_sizes[source] - BAND_GAP),
        sector_region2=(target, 0.15, 0.85),
        color=t_stat_cmap(norm_global(row["t_stat"])),
        alpha=1,   # solid, so the edge colors match the color bar
        r1=r_min if source in subfields else NETWORK_R[0],
        r2=r_min if target in subfields else NETWORK_R[0],
    )
    if n_edges[row.name] == 1:
        single_bands.append(band)
    else:
        circos.link(**band)

for band in single_bands:
    source = band["sector_region1"][0]
    border = dict(band, sector_region1=(source, 0, sector_sizes[source]), color="white")
    circos.link(**border, lw=0, allow_twist=False)
    circos.link(**band, lw=0.1, allow_twist=False)

# ------------------------------------------------------------
# 8. Metric Names, L/R and Print Size
# ------------------------------------------------------------
# Metric names in the middle of the gap at the top, each level with its row of the ring
gap_center = (circos.sectors[0].deg_lim[0] + circos.sectors[-1].deg_lim[1] - 360) / 2
for idx, metric_name in enumerate(unique_metrics):
    circos.text(METRIC_NAMES.get(metric_name, metric_name), r=r_min + (idx + 0.5) * track_thickness, deg=gap_center,
                size=METRIC_PT, ha="center", va="center")

page_mm = 170
fig = circos.plotfig(figsize=(page_mm / 25.4, page_mm / 25.4))
fig.set_layout_engine("none")
ax_size = RING_MM * circos.ax.get_ylim()[1] / NETWORK_R[1] / page_mm
circos.ax.set_position([0.5 - ax_size / 2, 0.5 - ax_size / 2, ax_size, ax_size])

for label, side in (("L", -1), ("R", 1)):
    fig.text(0.5 + side * 0.5 * RING_MM / page_mm, 0.5 - 0.55 * RING_MM / page_mm, label,
             fontsize=LR_PT, fontweight="bold", ha="center", va="center")

# The color bar is saved by the Fig. 2b script (Fig2_colorbar.pdf). It fits both panels
# because both scripts use the same COLOR_LIMIT.

OUTPUT_PDF = OUTPUT.replace(".png", ".pdf")
Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)
# The labels are the outermost parts of the figure, so crop to them.
renderer = fig.canvas.get_renderer()
edges_of_labels = mpl.transforms.Bbox.union([t.get_window_extent(renderer) for t in [*circos.ax.texts, *fig.texts]])
crop = edges_of_labels.transformed(fig.dpi_scale_trans.inverted()).padded(0.02)
fig.savefig(OUTPUT_PDF, bbox_inches=crop)
fig.savefig(OUTPUT, dpi=600, bbox_inches=crop)
plt.show()

print(f"\nSaved connectogram to: {OUTPUT_PDF} and {OUTPUT}")
print(f"Mapped parcels plotted: {len(hcp)}")
print(f"Significant edges plotted: {len(sig_edges)}")
