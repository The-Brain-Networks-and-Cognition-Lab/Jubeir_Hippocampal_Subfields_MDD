#!/usr/bin/env python3

# MDD vs HC differences in graph metrics (Supplementary Tables 4 and 5)
# Input:  results/graph_metrics/, data/clinical_mdd_hc.csv
# Output: results/graph_metrics_group_tests/
# 10,000 permutations of group labels; FDR across all 72 tests (Pfdr_all)

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import patsy
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

N_PERMUTATIONS = 10000
SEED = 123
ALPHA = 0.05
CONDITIONS = ("zero_negative", "abs_fc")          # main analysis; absolute edge weights (Supp. Table 5)
METRICS = ["strength", "clustering_coefficient", "closeness_centrality", "betweenness_centrality",
           "participation_coefficient", "eigenvector_centrality"]

# Participants with inadequate right hippocampal segmentation (IDs are kept out of the code)
EXCLUSIONS = pd.read_csv("data/participant_exclusions.csv", dtype=str)
RIGHT_HEMI_EXCLUDE = set(EXCLUSIONS.loc[EXCLUSIONS["scope"] == "right_hippocampus", "mdcid"])


def normalize_id_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def detect_hemisphere(roi: str) -> str:
    roi_l = str(roi).lower()
    if "_right" in roi_l or ".rh." in roi_l or roi_l.endswith("_r"):
        return "right"
    if "_left" in roi_l or ".lh." in roi_l or roi_l.endswith("_l"):
        return "left"
    return "unknown"


def permutation_test_group_effect(df: pd.DataFrame, metric: str, volume_col: str,
                                  n_permutations: int, rng: np.random.Generator) -> dict:
    """OLS group effect with covariates; p from shuffling the group column with covariates held fixed."""
    formula = f"{metric} ~ group_clinical + age + C(gender) + mirqc_fd_mean + {volume_col}"
    observed = smf.ols(formula=formula, data=df).fit()
    t_obs = float(observed.tvalues["group_clinical"])
    df_resid = float(observed.df_resid)
    ci = observed.conf_int(alpha=0.05).loc["group_clinical"]

    y_mat, X_mat = patsy.dmatrices(formula, data=df, return_type="dataframe")
    y = y_mat.to_numpy().ravel()
    X = X_mat.to_numpy()
    g = X_mat.columns.get_loc("group_clinical")
    n_obs, n_features = X.shape
    dof = n_obs - n_features

    null_t = np.zeros(n_permutations)
    X_perm = X.copy()
    n_ok = 0
    for _ in range(n_permutations):
        X_perm[:, g] = X[rng.permutation(n_obs), g]
        try:
            beta, _, _, _ = np.linalg.lstsq(X_perm, y, rcond=None)
            resid = y - X_perm @ beta
            se = np.sqrt(np.sum(resid ** 2) / dof * np.linalg.pinv(X_perm.T @ X_perm)[g, g])
            null_t[n_ok] = beta[g] / se
            n_ok += 1
        except Exception:
            continue
    null_t = null_t[:n_ok]

    return {
        "beta": float(observed.params["group_clinical"]),
        "se": float(observed.bse["group_clinical"]),
        "t": t_obs,
        "beta_ci_low": float(ci.iloc[0]),
        "beta_ci_high": float(ci.iloc[1]),
        "partial_r2": t_obs ** 2 / (t_obs ** 2 + df_resid),       # t^2 / (t^2 + df_resid)
        "df_resid": df_resid,
        "Adj R2": float(observed.rsquared_adj),
        "praw": float(observed.pvalues["group_clinical"]),
        "pperm": (1.0 + np.sum(np.abs(null_t) >= abs(t_obs))) / (n_ok + 1.0),   # two-sided, (k + 1) / (N + 1)
    }


def run_condition(metrics_csv: Path, clinical: pd.DataFrame, output_dir: Path, condition: str) -> None:
    print(f"\n=== Condition: {condition} ===")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(metrics_csv)
    metrics["subject_id"] = normalize_id_series(metrics["subject_id"])

    rng = np.random.default_rng(SEED)
    rows: List[dict] = []

    for roi in pd.unique(metrics["roi"].dropna()):
        roi = str(roi)
        hemi = detect_hemisphere(roi)
        volume_col = f"{roi}_stand_volume"            # subfield volume / eTIV
        if volume_col not in clinical.columns:
            raise KeyError(f"No volume column '{volume_col}' in the clinical table")

        df = metrics.loc[metrics["roi"].astype(str) == roi, ["subject_id", "roi"] + METRICS].merge(
            clinical, left_on="subject_id", right_on="mdcid", how="inner", suffixes=("", "_clinical"))
        df[volume_col] = pd.to_numeric(df[volume_col], errors="coerce")
        df["group_clinical"] = (df["clinical"].astype(str) == "Clinical").astype(int)
        if hemi == "right":
            df = df.loc[~df["mdcid"].astype(str).isin(RIGHT_HEMI_EXCLUDE)].copy()

        for metric in METRICS:
            model_df = df.dropna(subset=[metric, "age", "gender", "mirqc_fd_mean", volume_col, "clinical"]).copy()
            res = permutation_test_group_effect(model_df, metric, volume_col, N_PERMUTATIONS, rng)
            rows.append({"condition": condition, "roi": roi, "hemisphere": hemi, "metric": metric,
                         "subfield_volume_col": volume_col, "n_subjects": len(model_df),
                         "n_mdd": int((model_df["group_clinical"] == 1).sum()),
                         "n_hc": int((model_df["group_clinical"] == 0).sum()), **res})
            print(f"  {roi:16s} {metric:26s} n={len(model_df)}  t={res['t']:6.2f}  pperm={res['pperm']:.4f}")

    out = pd.DataFrame(rows)
    out["Pfdr_all"] = multipletests(out["pperm"].astype(float).values, alpha=ALPHA, method="fdr_bh")[1]   # BH across all tests
    print(f"  FDR across {len(out)} tests")
    out.to_csv(output_dir / "permutation_group_results_long.csv", index=False)
    sig = out.loc[out["Pfdr_all"] < ALPHA, ["condition", "roi", "metric", "beta", "beta_ci_low", "beta_ci_high",
                                             "t", "partial_r2", "pperm", "Pfdr_all"]]
    sig.to_csv(output_dir / "significant_permutation_group_pairs_after_fdr_all.csv", index=False)
    print(f"  {len(sig)} significant after FDR")


def main() -> None:
    ap = argparse.ArgumentParser(description="MDD vs HC permutation tests of hippocampal subfield graph metrics.")
    ap.add_argument("--metrics-root", type=Path, default=Path("results/graph_metrics"))
    ap.add_argument("--clinical-csv", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("results/graph_metrics_group_tests"))
    a = ap.parse_args()

    clinical = pd.read_csv(a.clinical_csv)
    clinical["mdcid"] = normalize_id_series(clinical["mdcid"])
    for condition in CONDITIONS:
        run_condition(a.metrics_root / condition / "hippocampal_subfield_node_metrics_long.csv",
                      clinical, a.output_dir / condition, condition)
    print(f"\nFinished. Outputs in {a.output_dir}")


if __name__ == "__main__":
    main()
