#!/usr/bin/env python3
# MDD vs HC differences in subfield-to-network strength (Supplementary Table 6, Figure 2b)
# Input:  results/network_strength/, data/clinical_mdd_hc.csv
# Output: results/network_strength_group_tests/
# 10,000 permutations of group labels; FDR across all 156 tests (Pfdr_all)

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
MODE = "positive_only"

# Participants with inadequate right hippocampal segmentation
EXCLUSIONS = pd.read_csv("data/participant_exclusions.csv", dtype=str)
RIGHT_HEMI_EXCLUDE = set(EXCLUSIONS.loc[EXCLUSIONS["scope"] == "right_hippocampus", "mdcid"])


def normalize_id_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def detect_hemisphere(seed: str) -> str:
    s = str(seed).lower()
    return "right" if s.endswith("_right") else "left" if s.endswith("_left") else "unknown"


def volume_column(seed: str, clinical_columns) -> str:
    """The subfield's standardized volume (volume / eTIV)."""
    wanted = f"{seed}_stand_volume".lower()
    hits = [c for c in clinical_columns if c.lower() == wanted]
    if len(hits) != 1:
        raise KeyError(f"Expected one column named {seed}_stand_volume in the clinical table; found {hits}")
    return hits[0]


def permutation_test_group_effect(df: pd.DataFrame, volume_col: str, n_permutations: int,
                                  rng: np.random.Generator) -> dict:
    """OLS group effect with covariates; p from shuffling the group column with covariates held fixed."""
    formula = f"strength_sum ~ group_clinical + age + C(gender) + mirqc_fd_mean + {volume_col}"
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


def main() -> None:
    ap = argparse.ArgumentParser(description="MDD vs HC permutation tests of subfield-to-network strength.")
    ap.add_argument("--network-strength-dir", type=Path, default=Path("results/network_strength"))
    ap.add_argument("--clinical-csv", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=Path("results/network_strength_group_tests"))
    a = ap.parse_args()

    clinical = pd.read_csv(a.clinical_csv)
    clinical.columns = clinical.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()   # Excel byte-order mark
    clinical["mdcid"] = normalize_id_series(clinical["mdcid"])
    clinical["group_clinical"] = (clinical["clinical"].astype(str) == "Clinical").astype(int)

    strength = pd.read_csv(a.network_strength_dir / MODE / "ca1_network_strength_long.csv")
    strength["mdcid"] = normalize_id_series(strength["mdcid"])
    if strength.duplicated(subset=["mdcid", "seed", "network"]).any():
        raise ValueError("More than one row per participant x subfield x network in the network strength file.")

    out_dir = a.output_dir / MODE
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows: List[dict] = []

    for seed in strength["seed"].dropna().unique():
        hemi = detect_hemisphere(seed)
        vol = volume_column(seed, clinical.columns)
        df = strength.loc[strength["seed"] == seed].merge(clinical, on="mdcid", how="inner", suffixes=("", "_clinical"))
        df[vol] = pd.to_numeric(df[vol], errors="coerce")
        if hemi == "right":
            df = df.loc[~df["mdcid"].isin(RIGHT_HEMI_EXCLUDE)].copy()

        for net in strength["network"].dropna().unique():
            if str(net).strip().lower() == "hippocampus":        # subfield-to-subfield connections are not a network test
                continue
            model_df = df.loc[df["network"] == net].dropna(
                subset=["strength_sum", "age", "gender", "mirqc_fd_mean", vol, "clinical"]).copy()
            res = permutation_test_group_effect(model_df, vol, N_PERMUTATIONS, rng)
            rows.append({"condition": MODE, "seed": seed, "hemisphere": hemi, "network": net,
                         "metric_key": "strength_sum", "subfield_volume_col": vol,
                         "n_subjects": len(model_df), "n_mdd": int((model_df["group_clinical"] == 1).sum()),
                         "n_hc": int((model_df["group_clinical"] == 0).sum()), **res})
            print(f"  {seed:16s} {str(net):22s} n={len(model_df)}  t={res['t']:6.2f}  pperm={res['pperm']:.4f}")

    out = pd.DataFrame(rows)
    out["Pfdr_all"] = multipletests(out["pperm"].astype(float).values, alpha=ALPHA, method="fdr_bh")[1]   # BH across all tests
    print(f"FDR across {len(out)} tests")
    out.to_csv(out_dir / "permutation_network_strength_results_long.csv", index=False)
    out.loc[out["Pfdr_all"] < ALPHA].to_csv(out_dir / "significant_network_strength_fdr_all.csv", index=False)
    print(f"{int((out['Pfdr_all'] < ALPHA).sum())} significant after FDR. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
