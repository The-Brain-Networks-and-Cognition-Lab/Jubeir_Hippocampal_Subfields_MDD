#!/usr/bin/env python3
# MDD vs HC differences in whole-hippocampus graph metrics (Supplementary Table 9)
# Input:  results/graph_metrics_whole_hippocampus/, data/clinical_whole_hippocampus.csv
# Output: results/graph_metrics_whole_hippocampus_group_tests/group_results.csv
# 10,000 permutations of group labels; FDR across all 12 tests (Pfdr)

from __future__ import annotations

import argparse
from pathlib import Path

import patsy
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import fdrcorrection

ALPHA = 0.05
N_PERMUTATIONS = 10000
SEED = 42                 

# Participants with inadequate right hippocampal segmentation 
EXCLUSIONS = pd.read_csv("data/participant_exclusions.csv", dtype=str)
RIGHT_HEMI_EXCLUDE = set(EXCLUSIONS.loc[EXCLUSIONS["scope"] == "right_hippocampus", "mdcid"])

GRAPH_METRICS = ["strength", "clustering_coefficient", "closeness_centrality", "betweenness_centrality",
                 "participation_coefficient", "eigenvector_centrality"]
VOLUME_COLUMN = {"left": "Left_Hippocampus_stand_volume",      # stand vol = hippocampal volume / eTIV
                 "right": "Right_Hippocampus_stand_volume"}


def normalize_id(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def is_whole_hippocampus_roi(roi: str) -> bool:
    return str(roi).strip() in {"Left.Hippocampus", "Right.Hippocampus", "Left-Hippocampus", "Right-Hippocampus"}


def ols_t(X: np.ndarray, y: np.ndarray, g: int, dof: int) -> float:
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta[g] / np.sqrt(np.sum(resid ** 2) / dof * np.linalg.pinv(X.T @ X)[g, g])


def permutation_p(df: pd.DataFrame, formula: str) -> float:
    """Two-sided p from shuffling the group column with covariates held fixed: (k + 1) / (N + 1)."""
    y_mat, X_mat = patsy.dmatrices(formula, data=df, return_type="dataframe")
    y = y_mat.to_numpy().ravel()
    X = X_mat.to_numpy()
    g = X_mat.columns.get_loc("group_clinical")
    n_obs, n_features = X.shape
    dof = n_obs - n_features
    t_obs = ols_t(X, y, g, dof)

    rng = np.random.default_rng(SEED)
    null_t = np.zeros(N_PERMUTATIONS)
    X_perm = X.copy()
    for i in range(N_PERMUTATIONS):
        X_perm[:, g] = X[rng.permutation(n_obs), g]
        null_t[i] = ols_t(X_perm, y, g, dof)
    return (np.sum(np.abs(null_t) >= abs(t_obs)) + 1) / (N_PERMUTATIONS + 1)


def main():
    ap = argparse.ArgumentParser(description="MDD vs HC permutation tests of whole-hippocampus graph metrics.")
    ap.add_argument("--metrics-csv", type=Path, required=True)
    ap.add_argument("--clinical-csv", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)

    metrics = pd.read_csv(a.metrics_csv)
    metrics = metrics.loc[metrics["roi"].apply(is_whole_hippocampus_roi)].copy()
    metrics["subject_id"] = normalize_id(metrics["subject_id"])
    clinical = pd.read_csv(a.clinical_csv)
    clinical["mdcid"] = normalize_id(clinical["mdcid"])

    rows = []
    for roi in pd.unique(metrics["roi"].dropna()):
        roi = str(roi)
        hemi = "right" if "right" in roi.lower() else "left"
        volume_col = VOLUME_COLUMN[hemi]
        df = metrics.loc[metrics["roi"].astype(str) == roi].merge(clinical, left_on="subject_id", right_on="mdcid", how="inner")
        df["group_clinical"] = (df["clinical"].astype(str) == "Clinical").astype(int)
        if hemi == "right":
            df = df.loc[~df["mdcid"].astype(str).isin(RIGHT_HEMI_EXCLUDE)].copy()

        for metric in GRAPH_METRICS:
            model_df = df.copy()
            model_df[metric] = pd.to_numeric(model_df[metric], errors="coerce")
            model_df[volume_col] = pd.to_numeric(model_df[volume_col], errors="coerce")
            model_df = model_df.dropna(subset=[metric, "group_clinical", "age", "gender", "mirqc_fd_mean", volume_col])

            formula = f"{metric} ~ group_clinical + age + C(gender) + mirqc_fd_mean + {volume_col}"
            model = smf.ols(formula=formula, data=model_df).fit()
            t_obs = float(model.tvalues["group_clinical"])
            df_resid = float(model.df_resid)
            ci = model.conf_int(alpha=0.05).loc["group_clinical"]
            pperm = permutation_p(model_df, formula)
            print(f"{roi} | {metric}: t = {t_obs:.4f}, pperm = {pperm:.4g}")

            rows.append({
                "roi": roi, "hemisphere": hemi, "metric": metric, "volume_col": volume_col,
                "n_subjects": len(model_df),
                "n_mdd": int((model_df["group_clinical"] == 1).sum()),
                "n_hc": int((model_df["group_clinical"] == 0).sum()),
                "beta": float(model.params["group_clinical"]),
                "se": float(model.bse["group_clinical"]),
                "t": t_obs,
                "beta_ci_low": float(ci.iloc[0]),
                "beta_ci_high": float(ci.iloc[1]),
                "partial_r2": t_obs ** 2 / (t_obs ** 2 + df_resid),     # t^2 / (t^2 + df_resid)
                "df_resid": df_resid,
                "Adj R2": float(model.rsquared_adj),
                "praw": float(model.pvalues["group_clinical"]),
                "pperm": float(pperm),
            })

    results = pd.DataFrame(rows)
    results["Pfdr"] = np.round(fdrcorrection(results["pperm"].astype(float).values, alpha=ALPHA)[1], 4)   # BH across the 12 tests
    out = a.output_dir / "group_results.csv"
    results.to_csv(out, index=False)
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
