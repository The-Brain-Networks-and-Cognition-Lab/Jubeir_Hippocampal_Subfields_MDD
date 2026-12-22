#!/usr/bin/env python3
# Figure 4b-c: left CA1 strength along the long axis, shown on the hippocampal surface
# Input:  CA1bins_*.shape.gii from 03_bins_to_surface.py
# Output: results/figures/Fig4bc_CA1bins_surface.png and .pdf
# HC and MDD share one colour scale; the difference map (MDD - HC) has its own

"""
FIGURE 4b-c: left CA1 connectivity strength along the hippocampal long axis on HippoMaps canonical surfaces.

  HC mean  |  MDD mean  |  MDD - HC (adjusted)      each shown folded + unfolded, left hemisphere
  HC and MDD share ONE colour scale so the groups can be compared; the adjusted difference has its own
  scale, centred on 0 (it shows the per-bin statistics reported in the paper).
"""

import sys
import types
import importlib.util
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

# ------------------------------------------------------------------ settings
CMAP_MEANS = "viridis"           # HC and MDD mean strength (shared scale)
CMAP_DIFF = "coolwarm"         # adjusted MDD - HC difference (-max to max)
ORDER = ("HC", "MDD", "diff")  # panel order, left to right
NAN_COLOR = (0.75, 0.75, 0.75, 1.0)   # outside CA1
SCALE = 3                      # screenshot magnification (3 = print quality)
N_VERTICES = 7262              # HippUnfold den-0p5mm hippocampal surface
TITLES = {"HC": "HC", "MDD": "MDD", "diff": "MDD vs. HC"}
LABEL_MEANS = "Left CA1 connectivity strength"
LABEL_DIFF = "Group difference (MDD − HC)"

# ------------------------------------------------------------------ HippoMaps (modules loaded directly from the copy)
repo_dir = Path("hippomaps").resolve() / "hippomaps"
files_dir = Path("results/CA1_long_axis")
out_dir = Path("results/figures")
out_dir.mkdir(parents=True, exist_ok=True)

hippomaps_pkg = types.ModuleType("hippomaps")
hippomaps_pkg.__path__ = [str(repo_dir)]
sys.modules["hippomaps"] = hippomaps_pkg
for name in ("utils", "plotting"):
    spec = importlib.util.spec_from_file_location(f"hippomaps.{name}", str(repo_dir / f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[f"hippomaps.{name}"] = mod
    spec.loader.exec_module(mod)
plotting = sys.modules["hippomaps.plotting"]


# ------------------------------------------------------------------ helpers
def load(fname):
    """One surface map as a float vector; vertices with value 0 or NaN (outside CA1) become NaN."""
    path = files_dir / fname
    if not path.is_file():
        sys.exit(f"ERROR: {path} not found (run 03_bins_to_surface.py first)")
    x = nib.load(str(path)).darrays[0].data.astype(float)
    if x.size != N_VERTICES:
        sys.exit(f"ERROR: {fname} has {x.size} vertices, expected {N_VERTICES} (den-0p5mm hippocampus, no dentate)")
    x[x == 0] = np.nan
    return x


def atlas_ca1():
    """Anatomical CA1 (label 2) of the HippoMaps multihist7 atlas on the den-0p5mm hippocampal surface."""
    f = (repo_dir / "resources" / "parc-multihist7" /
         "sub-0_hemi-0_space-0_den-0p5mm_label-hipp_atlas-multihist7_subfields.label.gii")
    return nib.load(str(f)).darrays[0].data == 2


def snapshot(x, fname, cmap, color_range, nan_color=NAN_COLOR):
    """Left hemisphere, folded + unfolded, saved as a PNG (colour bars are drawn separately)."""
    path = out_dir / fname
    plotting.surfplot_canonical_foldunfold(
        x[:, None, None], hemis=["L"], labels=["hipp"], den="0p5mm", cmap=cmap,
        color_range=tuple(color_range), nan_color=nan_color,
        screenshot=True, filename=str(path), scale=(SCALE, SCALE), transparent_bg=False)
    return path


def crop(path, pad=10):
    """The image with its white margins removed."""
    img = plt.imread(str(path))[..., :3]
    content = np.where((img < .98).any(axis=2))
    r0, r1 = max(content[0].min() - pad, 0), min(content[0].max() + pad, img.shape[0])
    c0, c1 = max(content[1].min() - pad, 0), min(content[1].max() + pad, img.shape[1])
    return img[r0:r1, c0:c1]


# ------------------------------------------------------------------ data
maps = {"HC": load("CA1bins_HCmean.shape.gii"),
        "MDD": load("CA1bins_MDDmean.shape.gii"),
        "diff": load("CA1bins_diffadj.shape.gii")}

masks = {k: np.isfinite(v) for k, v in maps.items()}
if not (np.array_equal(masks["HC"], masks["MDD"]) and np.array_equal(masks["HC"], masks["diff"])):
    print("WARNING: the three maps do not cover the same vertices - were they made in the same run of 03_bins_to_surface.py?")
atl = atlas_ca1()
overlap = (masks["HC"] & atl).sum() / masks["HC"].sum()
print(f"CA1: {masks['HC'].sum()} vertices with data, {atl.sum()} in the multihist7 atlas; "
      f"{100 * overlap:.1f}% of the mapped vertices lie in atlas CA1")
if overlap < .95:
    print("  WARNING: mapped vertices and atlas CA1 disagree - check the --labels file used in 03_bins_to_surface.py")

# values are constant within each bin, so use the exact range (percentiles would clip whole bins)
both = np.concatenate([maps["HC"][masks["HC"]], maps["MDD"][masks["MDD"]]])
vmin, vmax = float(np.min(both)), float(np.max(both))
dmax = float(np.nanmax(maps["diff"]))
dmax = np.ceil(dmax * 2) / 2                    # round up to the next 0.5 for a clean colour bar
print(f"shared HC/MDD colour range: {vmin:.2f} to {vmax:.2f}; difference: {-dmax:.1f} to {dmax:.1f}")

# ------------------------------------------------------------------ single panels
print("rendering surfaces ...")
panels = {
    "HC": snapshot(maps["HC"], "CA1bins_HC.png", CMAP_MEANS, (vmin, vmax)),
    "MDD": snapshot(maps["MDD"], "CA1bins_MDD.png", CMAP_MEANS, (vmin, vmax)),
    "diff": snapshot(maps["diff"], "CA1bins_diff.png", CMAP_DIFF, (-dmax, dmax)),
}

# ------------------------------------------------------------------ assembled figure
plt.rcParams.update({"font.family": "sans-serif", "font.size": 9})
fig = plt.figure(figsize=(8.4, 3.5))
gs = fig.add_gridspec(2, 3, height_ratios=[1, .13], wspace=.04, hspace=.15,
                      left=.01, right=.99, top=.89, bottom=.17)
for j, key in enumerate(ORDER):
    a = fig.add_subplot(gs[0, j])
    a.imshow(crop(panels[key]))
    a.axis("off")
    a.set_title(TITLES[key], fontsize=10, fontweight="bold")


def colorbar(cell, cmap, lo, hi, label):
    cax = fig.add_subplot(cell)
    pos = cax.get_position()
    cax.set_position([pos.x0 + pos.width * .2, pos.y0, pos.width * .6, pos.height * .5])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(lo, hi), cmap), cax=cax,
                      orientation="horizontal")
    cb.locator = matplotlib.ticker.MaxNLocator(nbins=4)
    cb.update_ticks()
    cb.set_label(label, fontsize=9)


i_means = [ORDER.index("HC"), ORDER.index("MDD")]
if abs(i_means[0] - i_means[1]) == 1:            # HC and MDD next to each other: one bar under both
    c0 = min(i_means)
    colorbar(gs[1, c0:c0 + 2], CMAP_MEANS, vmin, vmax, LABEL_MEANS)
else:
    colorbar(gs[1, i_means[0]], CMAP_MEANS, vmin, vmax, LABEL_MEANS)
colorbar(gs[1, ORDER.index("diff")], CMAP_DIFF, -dmax, dmax, LABEL_DIFF)

for ext in ("png", "pdf"):
    fig.savefig(out_dir / f"Fig4bc_CA1bins_surface.{ext}", dpi=300, facecolor="white")
plt.close(fig)
print(f"Done: {out_dir / 'Fig4bc_CA1bins_surface.png'} (+ single panels)")
