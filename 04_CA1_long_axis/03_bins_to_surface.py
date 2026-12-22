#!/usr/bin/env python3
# Puts the long-axis bin values onto a template hippocampal surface (for Figure 4b-c)
# Input:  results/CA1_long_axis/, HippoMaps template surfaces
# Output: results/CA1_long_axis/CA1bins_*.shape.gii (read by 04_fig4bc_hippomaps.py), a vertex table and a check image
# Each template vertex inside CA1 gets the value of the bin its A/P position falls in (same cutoffs as
# 01_long_axis_bin_model.R); all other vertices are NaN.

import argparse, csv, os, sys
import numpy as np
import nibabel as nib

COLS = ["HC_mean", "MDD_mean", "diff_adj_beta"]


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load_surface(path):
    """Vertices and faces of a .surf.gii, selected by intent (array order differs between files)."""
    g = nib.load(path)
    v = g.agg_data("NIFTI_INTENT_POINTSET"); f = g.agg_data("NIFTI_INTENT_TRIANGLE")
    if v is None or f is None or (isinstance(v, tuple) and not len(v)):
        sys.exit(f"{path}: could not find vertex (POINTSET) and face (TRIANGLE) arrays")
    return np.asarray(v, dtype=float), np.asarray(f, dtype=int)


def load_labels(path):
    if path.endswith(".gii"):
        g = nib.load(path)
        lab = np.asarray(g.darrays[0].data).astype(int).ravel()
        table = {}
        try:
            table = {lbl.label.strip().upper(): int(lbl.key) for lbl in g.labeltable.labels if lbl.label}
        except Exception:
            pass
        return lab, table
    if path.endswith(".npy"):
        return np.load(path).astype(int).ravel(), {}
    return np.loadtxt(path).astype(int).ravel(), {}


def main():
    ap = argparse.ArgumentParser(description="Long-axis bin values on the HippoMaps template surface (Figure 4b-c).")
    ap.add_argument("--results", required=True, help="results/CA1_long_axis")
    ap.add_argument("--unfold", required=True, help="unfolded template surface (den-0p5mm)")
    ap.add_argument("--folded", required=True, help="folded (canonical) template surface, same density")
    ap.add_argument("--labels", required=True, help="multihist7 subfield labels, same density")
    a = ap.parse_args()
    out = os.path.join(a.results, "CA1_bins_surface")

    # ---------------- bin results from 01_long_axis_bin_model.R ----------------
    cut = read_csv(os.path.join(a.results, "bin_cutoffs.csv"))
    lower = np.array([float(r["ap_lower"]) for r in cut]); upper = np.array([float(r["ap_upper"]) for r in cut])
    nb = len(cut)
    long = read_csv(os.path.join(a.results, "bin_strength_long.csv"))
    means = {g: np.full(nb, np.nan) for g in ("HC", "MDD")}
    for g in ("HC", "MDD"):
        for b in range(1, nb + 1):
            v = [float(r["strength"]) for r in long if r["group"] == g and int(r["bin"]) == b and r["strength"] not in ("", "NA")]
            means[g][b - 1] = np.mean(v) if v else np.nan
    pb = {int(r["bin"]): r for r in read_csv(os.path.join(a.results, "per_bin_group_effects.csv"))}
    beta = np.array([float(pb[b]["beta"]) for b in range(1, nb + 1)])
    per_bin = np.column_stack([means["HC"], means["MDD"], beta])

    # ---------------- template surface: A/P per vertex ----------------
    # The long axis is the longest dimension of the unfolded surface, scaled 0-1
    uv, faces = load_surface(a.unfold)
    ext = uv.max(0) - uv.min(0)
    axis = int(np.argmax(ext))
    apv = (uv[:, axis] - uv[:, axis].min()) / ext[axis]

    # Which end is anterior, so that A/P = 0 is anterior as in HippUnfold
    fv, ff = load_surface(a.folded)
    if fv.shape[0] != uv.shape[0]:
        sys.exit(f"--folded has {fv.shape[0]} vertices but --unfold has {uv.shape[0]}: use the same density")
    # (1) anatomy: the hippocampal head is far bulkier than the tail, so the anterior half of the long axis
    #     carries more FOLDED surface area. This does not depend on how the template's axes are oriented.
    tri = fv[ff]; tri_area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    v_area = np.bincount(ff.ravel(), weights=np.repeat(tri_area, 3), minlength=fv.shape[0]) / 3
    a_low, a_high = v_area[apv < 0.5].sum(), v_area[apv >= 0.5].sum()
    head_at_low = a_low > a_high
    print(f"Check 1 (anatomy): folded surface area {a_low:.0f} mm2 at the low end vs {a_high:.0f} mm2 at the high end "
          f"of the unfolded axis -> head (anterior) is at the {'low' if head_at_low else 'high'} end")
    # (2) coordinates: in RAS, larger y = more anterior
    r = np.corrcoef(apv, fv[:, 1])[0, 1]
    print(f"Check 2 (coordinates): correlation of the unfolded axis with folded y = {r:+.2f} "
          f"-> anterior at the {'high' if r > 0 else 'low'} end if the template is RAS-oriented")
    if (r > 0) == head_at_low:
        print("  WARNING: the two checks disagree; the anatomy check is used. Inspect the check image.")
    flipped = not head_at_low
    if flipped:
        apv = 1 - apv
    print(f"  -> A/P = 0 set to the anterior end ({'axis flipped' if flipped else 'no flip needed'})")

    # ---------------- CA1 vertices ----------------
    lab, table = load_labels(a.labels)
    if lab.shape[0] != uv.shape[0]:
        sys.exit(f"--labels has {lab.shape[0]} values but the surface has {uv.shape[0]} vertices: use the same density")
    ca1 = table.get("CA1", 2)                                   # multihist7: CA1 = 2
    is_ca1 = lab == ca1
    print(f"CA1 label = {ca1}; {is_ca1.sum()} of {len(lab)} vertices")
    if is_ca1.sum() == 0:
        sys.exit("No CA1 vertices found (label values present: %s)" % np.unique(lab).tolist())

    # ---------------- assign bins ----------------
    b_idx = np.searchsorted(upper, apv, side="left")          # 0-based bin index; vertex at exactly a cutoff goes to the lower bin
    b_idx = np.clip(b_idx, 0, nb - 1)
    maps = np.full((uv.shape[0], len(COLS)), np.nan)
    maps[is_ca1] = per_bin[b_idx[is_ca1]]
    counts = np.bincount(b_idx[is_ca1], minlength=nb)
    print("CA1 vertices per bin (A/P range):")
    for k in range(nb):
        print(f"  bin {k+1}: {lower[k]:.3f}-{upper[k]:.3f}  {counts[k]:5d} vertices  "
              f"HC {per_bin[k,0]:.2f}  MDD {per_bin[k,1]:.2f}  adj diff {per_bin[k,2]:.2f}")

    # ---------------- write ----------------
    with open(out + "_maps.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["vertex", "ap"] + COLS)
        for i in range(uv.shape[0]):
            w.writerow([i, f"{apv[i]:.4f}"] + ["" if np.isnan(v) else f"{v:.6g}" for v in maps[i]])
    shape_names = {"HC_mean": "HCmean", "MDD_mean": "MDDmean", "diff_adj_beta": "diffadj"}
    written = []
    for col, short in shape_names.items():
        j = COLS.index(col)
        g1 = nib.gifti.GiftiImage(); g1.add_gifti_data_array(nib.gifti.GiftiDataArray(maps[:, j].astype(np.float32),
                                                             intent="NIFTI_INTENT_NONE", datatype="NIFTI_TYPE_FLOAT32"))
        fn = os.path.join(os.path.dirname(out) or ".", f"CA1bins_{short}.shape.gii"); nib.save(g1, fn); written.append(fn)
    print("Wrote", out + "_maps.csv", *written, sep="\n  ")

    # ---------------- check image (unfolded view; not a paper figure) ----------------
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt, matplotlib.tri as mtri
        other = [k for k in range(3) if k != axis]
        # long axis horizontal, anterior on the left
        xs = apv; ys = (uv[:, other[0]] if ext[other[0]] >= ext[other[1]] else uv[:, other[1]])
        tri = mtri.Triangulation(xs, ys, faces)
        panels = [("HC mean", 0, "viridis"), ("MDD mean", 1, "viridis"), ("MDD - HC (adjusted)", 2, "Reds")]
        vmin = np.nanmin(maps[:, :2]); vmax = np.nanmax(maps[:, :2])
        fig, axs = plt.subplots(3, 1, figsize=(6, 6.5), constrained_layout=True)
        for axp, (title, j, cmap) in zip(axs, panels):
            axp.tripcolor(tri, np.zeros(len(xs)), cmap="Greys", vmin=-1, vmax=4, shading="flat")
            vals = maps[:, j]; m = np.isnan(vals[faces]).any(1)
            t2 = mtri.Triangulation(xs, ys, faces, mask=m)
            kw = dict(vmin=vmin, vmax=vmax) if j < 2 else dict(vmin=0, vmax=np.nanmax(vals))
            pc = axp.tripcolor(t2, np.nan_to_num(vals), cmap=cmap, shading="gouraud", **kw)
            for c in upper[:-1]: axp.axvline(c, color="k", lw=0.5, ls=":")
            axp.set_title(title, fontsize=9); axp.set_yticks([]); axp.set_xlim(0, 1)
            fig.colorbar(pc, ax=axp, fraction=0.04)
        axs[-1].set_xlabel("A/P (0 = anterior)  [unfolded view, preview only]")
        fig.savefig(out + "_preview.png", dpi=150); print("  " + out + "_preview.png")
    except ImportError:
        print("matplotlib not available - skipped preview")


if __name__ == "__main__":
    main()
