#!/usr/bin/env python3
# Figure 2b: group differences in subfield-to-network strength
# Input:  results/network_strength_group_tests/
# Output: results/figures/Fig2b_network_heatmap.pdf and .png, and
#         results/figures/Fig2_colorbar.pdf (one color bar for Figures 2a and 2b)
# Color is the t statistic (positive = MDD > HC); * = FDR-corrected p <= 0.05

from __future__ import annotations

import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

# ============================================================
# Configuration
# ============================================================
BASE_DIR = Path("results/network_strength_group_tests/positive_only")

RESULTS_CSV = BASE_DIR / "permutation_network_strength_results_long.csv"
OUTPUT = "results/figures/Fig2b_network_heatmap.png"
OUTPUT_COLORBAR = "results/figures/Fig2_colorbar.pdf"

NETWORK_ORDER = [
    "Visual1",
    "Visual2",
    "Somatomotor",
    "Cingulo-Opercular",
    "Dorsal-Attention",
    "Language",
    "Frontoparietal",
    "Auditory",
    "Posterior-Multimodal",
    "Default",
    "Orbito-Affective",
    "Ventral-Multimodal",
    "Subcortical"
]

STRENGTH_METRIC_TERMS = ("strength",)

FDR_ALPHA = 0.05

COLOR_LIMIT = 6   # colors run from t = -6 to 6; keep the same number in the Fig. 2a script

# Print sizes for a full-width (183 mm) figure, with the PDF placed at 100%
HEATMAP_MM = (46.5, 76)   # width, height of the heatmap
LABEL_PT = 6.5            # network and subfield names, L and R, color bar title
TICK_PT = 5.5             # color bar numbers
STAR_PT = 9

# Network abbreviations (the same as in the Fig. 2a script)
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

plt.rcParams["font.family"] = "Arial"
plt.rcParams["pdf.fonttype"] = 42   # keep text as text in the PDF

# ============================================================
# Helpers
# ============================================================
def safe_float(value, default=np.nan):
    try:
        if pd.isna(value):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    canonical = {}
    aliases = {
        "roi": {"roi", "roi_mapped", "roi.name", "seed", "subfield"},
        "metric": {"metric", "graph_metric", "metric_key"},
        "t": {"t", "t_stat", "t_value", "tstat"},
        "Pfdr_all": {
            "pfdr", "pfdr_all", "p_perm_fdr", "p_fdr", "fdr", "pfdrall"
        },
        "p_perm": {
            "p_perm", "pperm", "p_uncorrected", "p_val", "p_value",
            "p", "p_perm_uncorrected"
        },
        "network": {"network", "target", "net"},
        "hemi": {"hemi", "hemisphere"},
    }

    for canonical_name, allowed in aliases.items():
        matches = [
            col for col in df.columns
            if str(col).strip().lower() in allowed
        ]
        if not matches:
            continue

        if len(matches) == 1:
            canonical[canonical_name] = df[matches[0]]
        else:
            combined = df[matches[0]].copy()
            for col in matches[1:]:
                combined = combined.combine_first(df[col])
            canonical[canonical_name] = combined

    out = pd.DataFrame(canonical, index=df.index)

    used = {col for cols in aliases.values() for col in df.columns
            if str(col).strip().lower() in cols}
    for col in df.columns:
        if col not in used and col not in out.columns:
            out[col] = df[col]

    return out


def detect_hemi_from_name(name: str) -> str:
    s = str(name).strip().lower()
    if s.startswith(("left", "l_", "l-", "lh_", "lh-")):
        return "L"
    if s.startswith(("right", "r_", "r-", "rh_", "rh-")):
        return "R"
    if s.endswith(("_left", "-left", "_l", "-l", "_lh", "-lh")):
        return "L"
    if s.endswith(("_right", "-right", "_r", "-r", "_rh", "-rh")):
        return "R"
    return "?"


def clean_subfield_name(name: str) -> str:
    s = re.sub(
        r"(_left|_right|_l|_r|-left|-right|-l|-r|left_|right_|l_|r_|lh_|rh_|lh-|rh-)",
        "",
        str(name),
        flags=re.I,
    ).strip()
    if s.lower() == "sub":
        return "Subiculum"
    return s.upper() if s.lower().startswith("ca") or s.lower() == "dg" else s.title()


def first_existing_metric(metrics: pd.Series) -> str:
    available = [str(x).strip() for x in metrics.dropna().unique()]
    for metric in available:
        ml = metric.lower()
        if any(term in ml for term in STRENGTH_METRIC_TERMS):
            return metric
    raise ValueError(
        "Could not find a strength metric. Available metric values are: "
        + ", ".join(available)
    )

# ============================================================
# Load and prepare data
# ============================================================
if not RESULTS_CSV.exists():
    raise FileNotFoundError(f"Results CSV not found: {RESULTS_CSV}")

_df = pd.read_csv(RESULTS_CSV)
df = standardize_columns(_df)

required = {"roi", "network", "t"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns: {sorted(missing)}")

metric_name = None
if "metric" in df.columns:
    metric_name = first_existing_metric(df["metric"])
    df = df[df["metric"].astype(str).str.strip() == metric_name].copy()

if df.empty:
    raise ValueError("No rows remain after selecting the strength metric.")

df["roi"] = df["roi"].astype(str).str.strip()
df["network"] = df["network"].astype(str).str.strip().str.title()
df["t"] = pd.to_numeric(df["t"], errors="coerce")

df["Pfdr_all"] = pd.to_numeric(df.get("Pfdr_all", np.nan), errors="coerce")

if "hemi" in df.columns:
    df["hemi"] = df["hemi"].astype(str).str.upper().str.strip()
    bad_hemi = ~df["hemi"].isin(["L", "R"])
    df.loc[bad_hemi, "hemi"] = df.loc[bad_hemi, "roi"].map(detect_hemi_from_name)
else:
    df["hemi"] = df["roi"].map(detect_hemi_from_name)

df["subfield"] = df["roi"].map(clean_subfield_name)

canonical = ["CA1", "CA2", "CA3", "CA4", "DG", "Subiculum"]
df = df[df["subfield"].isin(canonical) & df["hemi"].isin(["L", "R"])].copy()

if df.empty:
    raise ValueError("No canonical hippocampal subfield rows were found.")

network_order = list(NETWORK_ORDER) if NETWORK_ORDER else list(dict.fromkeys(df["network"].tolist()))

group_cols = ["hemi", "subfield", "network"]
agg = df.groupby(group_cols, as_index=False).agg(
    t=("t", "mean"),
    Pfdr_all=("Pfdr_all", "mean"),
)

# Axis orders
subfield_cols = [f"{hemi} {sub}" for hemi in ["L", "R"] for sub in canonical]
row_lookup = {(row.hemi, row.subfield): f"{row.hemi} {row.subfield}" for row in agg.itertuples()}
agg["col"] = [row_lookup[(h, s)] for h, s in zip(agg["hemi"], agg["subfield"])]

# Matrices flipped: Rows = networks, Columns = subfields
t_matrix = agg.pivot(index="network", columns="col", values="t").reindex(
    index=network_order, columns=subfield_cols
)
pfdr_matrix = agg.pivot(index="network", columns="col", values="Pfdr_all").reindex(
    index=network_order, columns=subfield_cols
)

# Color scale
finite_t = t_matrix.values[np.isfinite(t_matrix.values)]
if finite_t.size == 0:
    raise ValueError("No finite t statistics are available for plotting.")

if np.nanmax(np.abs(finite_t)) > COLOR_LIMIT:
    print(f"WARNING: largest |t| is {np.nanmax(np.abs(finite_t)):.2f}; values beyond {COLOR_LIMIT} get the darkest color")

norm = TwoSlopeNorm(vmin=-COLOR_LIMIT, vcenter=0, vmax=COLOR_LIMIT)
cmap = mpl.colormaps["RdBu_r"]

# ============================================================
# Plotting
# ============================================================
network_cmap = mpl.colormaps["tab20"]
max_idx = max(1, len(network_order) - 1)
net_color_map = {n: network_cmap(0.85 * (i / max_idx)) for i, n in enumerate(network_order)}

page_mm = (110, 120)
fig = plt.figure(figsize=(page_mm[0] / 25.4, page_mm[1] / 25.4))
ax = fig.add_axes([40 / page_mm[0], 15 / page_mm[1], HEATMAP_MM[0] / page_mm[0], HEATMAP_MM[1] / page_mm[1]])

masked_t = np.ma.masked_invalid(t_matrix.values.astype(float))

# Cells are drawn as shapes, not as a small image, so they stay sharp in the PDF
n_rows, n_cols = masked_t.shape
im = ax.pcolormesh(
    np.arange(n_cols + 1) - 0.5,
    np.arange(n_rows + 1) - 0.5,
    masked_t,
    cmap=cmap,
    norm=norm,
)
ax.set_xlim(-0.5, n_cols - 0.5)
ax.set_ylim(n_rows - 0.5, -0.5)   # first network at the top

# Cell grid (minor ticks)
ax.set_xticks(np.arange(len(subfield_cols) + 1) - 0.5, minor=True)
ax.set_yticks(np.arange(len(network_order) + 1) - 0.5, minor=True)
ax.grid(which="minor", linewidth=0.5, color="white")
ax.tick_params(which="minor", bottom=False, left=False, top=False)

# X-axis ticks (Subfields) on TOP - Angled with tick marks
ax.set_xticks(np.arange(len(subfield_cols)))
ax.set_xticklabels(
    [col.split(" ", 1)[1].replace("Subiculum", "Sub") for col in subfield_cols],
    fontsize=LABEL_PT,
    rotation=45,
    ha="left",
    va="bottom",
    rotation_mode="anchor"
)

# Enable top major tick marks explicitly
ax.tick_params(
    axis="x",
    which="major",
    top=True,
    labeltop=True,
    bottom=False,
    labelbottom=False,
    length=2,
    width=0.5,
    color="black",
    direction="out"
)

# Y-axis ticks (Networks)
ax.set_yticks(np.arange(len(network_order)))
ax.set_yticklabels([NETWORK_ABBREVIATIONS[n.lower()] for n in network_order], fontsize=LABEL_PT)
ax.tick_params(axis="y", which="major", length=0, pad=4)

# Colored Network Strip (left of each network row)
for i, network in enumerate(network_order):
    ax.add_patch(
        mpl.patches.Rectangle(
            (-0.72, i - 0.5),
            0.22,
            1.0,
            facecolor=net_color_map[network],
            edgecolor="none",
            clip_on=False,
            zorder=5,
        )
    )

# Hemisphere labels below the heatmap
for x, label in ((2.5, "L"), (8.5, "R")):
    ax.text(x, n_rows - 0.15, label, fontsize=LABEL_PT, fontweight="bold", ha="center", va="top")

# Vertical divider between L and R hemispheres
ax.axvline(5.5, color="#4A4A4A", linewidth=0.75)

# Significance markers (with +0.1 y-offset to center asterisks vertically)
for i, network in enumerate(network_order):
    for j, col in enumerate(subfield_cols):
        t_val = t_matrix.loc[network, col]
        if not np.isfinite(t_val):
            continue

        pfdr = pfdr_matrix.loc[network, col]

        if np.isfinite(pfdr) and pfdr <= FDR_ALPHA:
            ax.text(
                j, i + 0.1, "*",
                ha="center", va="center",
                fontsize=STAR_PT, fontweight="bold", color="black", zorder=10
            )

# Formatting adjustments
for spine in ax.spines.values():
    spine.set_visible(False)

OUTPUT_PDF = OUTPUT.replace(".png", ".pdf")
Path(OUTPUT).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_PDF, bbox_inches="tight", pad_inches=0.01, facecolor="white")
fig.savefig(OUTPUT, dpi=600, bbox_inches="tight", pad_inches=0.01, facecolor="white")

# One color bar for Fig. 2a and 2b, drawn from the same scale as the cells
bar_fig = plt.figure(figsize=(30 / 25.4, 40 / 25.4))
bar_ax = bar_fig.add_axes([0.3, 0.125, 0.1, 0.75])   # 3 mm wide, 30 mm tall
cbar = bar_fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar_ax, orientation="vertical",
                        ticks=[-COLOR_LIMIT, 0, COLOR_LIMIT])
bar_ax.set_yticks([-COLOR_LIMIT / 2, COLOR_LIMIT / 2], minor=True)
bar_ax.tick_params(which="major", labelsize=TICK_PT, length=2.5, width=0.5, pad=1.5)
bar_ax.tick_params(which="minor", length=1.5, width=0.5)
bar_ax.set_ylabel("T-stat (MDD > HC)", fontsize=LABEL_PT, labelpad=2)
cbar.outline.set_linewidth(0.5)
cbar.solids.set_edgecolor("face")
cbar.solids.set_rasterized(False)   # keep the bar sharp in the PDF
bar_fig.savefig(OUTPUT_COLORBAR, bbox_inches="tight", pad_inches=0.01)
plt.show()

print(f"Using metric: {metric_name!r}")
print(f"Saved: {OUTPUT_PDF}, {OUTPUT} and {OUTPUT_COLORBAR}")
