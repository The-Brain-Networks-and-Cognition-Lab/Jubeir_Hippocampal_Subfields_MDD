#!/usr/bin/env python3

# Graph metrics for every participant and hippocampal subfield
# Input:  data/fc_edges.csv, reference/HCP_to_network.csv, data/included_subjects_mdd.csv
# Output: results/graph_metrics/
# Run two ways: negative connections set to 0 (main analysis) and absolute values (Supp. Table 5)

from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import bct
from bct.algorithms import distance
import numpy as np
import pandas as pd

CONDITIONS = {
    "zero_negative": "Negative weights set to 0 (no edge)",
    "abs_fc": "Absolute FC weights",
}

SUBFIELD_TOKENS = {"ca1", "ca2", "ca3", "ca4", "dg", "subiculum"}


# ----------------------------------------------------------------------------- names / maps
def clean_name(name: str) -> str:
    value = str(name).strip().lower()
    value = re.sub(r"^ctx\.(lh|rh)\.", "", value)
    value = re.sub(r"\b(left|right)\b", "", value)
    value = re.sub(r"_(left|right)$", "", value)
    value = re.sub(r"[\._\-]", "", value)
    return value.replace(" ", "")


def is_subfield_label(label: str) -> bool:
    c = clean_name(label)
    return c in SUBFIELD_TOKENS or c.startswith("dg") or c.startswith("subiculum") or "dentategyrus" in c


def infer_edge_columns(df: pd.DataFrame) -> List[str]:
    cols = [c for c in df.columns if "_TO_" in c]
    if not cols:
        raise KeyError("No edge columns found (expected names like ROI_A_TO_ROI_B).")
    return cols


def split_edge(col: str) -> Tuple[str, str]:
    a, b = col.split("_TO_", 1)
    return a, b


def load_network_map(path: Path) -> pd.DataFrame:
    net = pd.read_csv(path)
    lc = {c.lower(): c for c in net.columns}
    roi_col = next((lc[c] for c in ("roi.name", "roi_name", "roi", "name") if c in lc), None)
    if roi_col is None or "network" not in lc:
        raise KeyError(f"Network map needs a ROI-name column (ROI / ROI.Name) and a 'network' column; found {list(net.columns)}")
    out = net[[roi_col, lc["network"]]].rename(columns={roi_col: "roi_name", lc["network"]: "network"}).dropna().copy()
    out["roi_clean"] = out["roi_name"].map(clean_name)
    bad = out.groupby("roi_clean")["network"].nunique()
    bad = bad[bad > 1]
    if len(bad):
        raise ValueError(f"These cleaned ROI names map to more than one network (left/right clash?): {list(bad.index)[:10]}")
    return out.drop_duplicates("roi_clean")


def map_nodes_to_networks(nodes: Sequence[str], lookup: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for node in nodes:
        c = clean_name(node)
        if c not in lookup:
            raise KeyError(f"Node '{node}' (cleaned '{c}') is not in the network map.")
        rows.append({"roi": node, "roi_clean": c, "network": lookup[c], "is_subfield": is_subfield_label(node)})
    return pd.DataFrame(rows)


def build_module_vector(nodes: Sequence[str], mapping: pd.DataFrame) -> np.ndarray:
    """Participation-coefficient modules: one per network in the map (12 CAB-NP networks, Subcortical, Hippocampus (all subfields))."""
    n2net = dict(zip(mapping["roi"], mapping["network"]))
    labels = [n2net[n] for n in nodes]
    ids = {lab: i + 1 for i, lab in enumerate(sorted(set(labels)))}
    return np.asarray([ids[l] for l in labels], dtype=int)


# ----------------------------------------------------------------------------- graph building / metrics
def transform_weights(v: np.ndarray, condition: str) -> np.ndarray:
    if condition == "abs_fc":
        return np.abs(v)
    return np.where(v > 0, v, 0.0)                    # zero_negative


def edge_index(edge_cols: Sequence[str], node_to_idx: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
    ij = np.array([[node_to_idx[a], node_to_idx[b]] for a, b in map(split_edge, edge_cols)])
    return ij[:, 0], ij[:, 1]


def build_W(values: np.ndarray, ii: np.ndarray, jj: np.ndarray, n: int, condition: str) -> np.ndarray:
    W = np.zeros((n, n))
    w = transform_weights(values, condition)
    W[ii, jj] = w
    W[jj, ii] = w
    np.fill_diagonal(W, 0.0)
    return W


def compute_closeness(spd: np.ndarray) -> np.ndarray:
    """1 / sum of shortest-path distances to the regions reachable from each node; NaN if none is reachable."""
    reachable = (spd > 0) & np.isfinite(spd)
    sum_dist = np.sum(np.where(reachable, spd, 0), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        closeness = 1.0 / sum_dist
    closeness[~np.any(reachable, axis=1)] = np.nan
    return closeness


def compute_metrics(task) -> Dict[str, np.ndarray]:
    W, ci = task
    L = np.zeros_like(W)                               # lengths = 1/weight; 
    pos = W > 0
    L[pos] = 1.0 / W[pos]
    spd, _ = distance.distance_wei(L)                  # unreachable pairs come back as inf
    return {
        "strength": np.asarray(bct.strengths_und(W)).reshape(-1),
        "clustering_coefficient": np.asarray(bct.clustering_coef_wu(W)).reshape(-1),
        "closeness_centrality": compute_closeness(spd),
        "betweenness_centrality": np.asarray(bct.betweenness_wei(L)).reshape(-1),
        "participation_coefficient": np.asarray(bct.participation_coef(W, ci, degree="undirected")).reshape(-1),
        "eigenvector_centrality": np.asarray(bct.eigenvector_centrality_und(W)).reshape(-1),
    }


METRIC_ORDER = ["strength", "clustering_coefficient", "closeness_centrality", "betweenness_centrality",
                "participation_coefficient", "eigenvector_centrality"]


def run_condition(fc: pd.DataFrame, id_col: str, edge_cols: List[str], nodes: List[str], mapping: pd.DataFrame,
                  condition: str, out_dir: Path, n_jobs: int) -> None:
    n = len(nodes)
    node_to_idx = {nd: i for i, nd in enumerate(nodes)}
    ii, jj = edge_index(edge_cols, node_to_idx)
    ci = build_module_vector(nodes, mapping)
    V = fc[edge_cols].to_numpy(float)
    Ws = [build_W(V[r], ii, jj, n, condition) for r in range(len(fc))]
    print(f"  {len(Ws)} subjects | {n} nodes | {n * (n - 1) // 2} possible edges")

    tasks = [(W, ci) for W in Ws]
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            results = list(ex.map(compute_metrics, tasks, chunksize=1))
    else:
        results = []
        for k, t in enumerate(tasks):
            results.append(compute_metrics(t))
            if (k + 1) % 5 == 0:
                print(f"    {k + 1}/{len(tasks)} subjects", flush=True)

    base = mapping.set_index("roi").loc[nodes].reset_index()
    frames, summary = [], []
    for r, res in enumerate(results):
        sid = str(fc.iloc[r][id_col])
        d = base[["roi", "roi_clean", "network", "is_subfield"]].copy()
        d.insert(0, "condition", condition)
        d.insert(0, "subject_id", sid)
        for m in METRIC_ORDER:
            d[m] = res[m]
        frames.append(d)
        W = Ws[r]
        nz = int(np.count_nonzero(np.triu(W, k=1)))
        possible = n * (n - 1) // 2
        summary.append({"subject_id": sid, "condition": condition, "n_nodes": n, "possible_edges": possible, "nonzero_edges": nz,
                        "density": nz / possible, "edge_weight_sum": float(np.triu(W, k=1).sum()),
                        "n_negative_raw_edges": int((V[r] < 0).sum())})
    allnodes = pd.concat(frames, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    allnodes.to_csv(out_dir / "all_node_metrics_long.csv", index=False)
    allnodes.loc[allnodes["is_subfield"]].to_csv(out_dir / "hippocampal_subfield_node_metrics_long.csv", index=False)
    S = pd.DataFrame(summary)
    S.to_csv(out_dir / "subject_metric_summary.csv", index=False)
    n_nan = allnodes.loc[allnodes["is_subfield"], METRIC_ORDER].isna().sum().sum()
    print(f"  density: min {S.density.min():.3f} / median {S.density.median():.3f} / max {S.density.max():.3f} | "
          f"missing subfield metric values: {int(n_nan)}")


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="Weighted graph metrics from the ROI-to-ROI FC edge table.")
    ap.add_argument("--fc-csv", type=Path, required=True)
    ap.add_argument("--network-map", type=Path, required=True)
    ap.add_argument("--include-ids", type=Path, required=True, help="CSV with a 'mdcid' column")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=1, help="parallel processes over subjects (speed only; results are the same)")
    a = ap.parse_args()

    id_col = "mdcid"
    fc = pd.read_csv(a.fc_csv)
    norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    fc[id_col] = norm(fc[id_col])
    include = set(norm(pd.read_csv(a.include_ids)["mdcid"]))
    missing = sorted(include - set(fc[id_col]))
    if missing:
        raise ValueError(f"Included subjects not found in the FC table: {missing}")
    fc = fc[fc[id_col].isin(include)].copy()
    if fc[id_col].duplicated().any():
        raise ValueError(f"Duplicate subject ids in the FC table: {fc.loc[fc[id_col].duplicated(), id_col].tolist()}")

    # Every participant's graph keeps all nodes (378 in the paper); a missing edge value stops the script
    edge_cols = infer_edge_columns(fc)
    fc[edge_cols] = fc[edge_cols].apply(pd.to_numeric, errors="coerce")
    nan_left = int(fc[edge_cols].isna().to_numpy().sum())
    if nan_left:
        who = fc.loc[fc[edge_cols].isna().any(axis=1), id_col].tolist()
        raise ValueError(f"{nan_left} missing edge values for subjects {who[:10]}")

    nodes = sorted({nd for c in edge_cols for nd in split_edge(c)})
    if len(edge_cols) != len(nodes) * (len(nodes) - 1) // 2:
        raise ValueError("The FC table does not contain every pair of nodes once.")
    net = load_network_map(a.network_map)
    mapping = map_nodes_to_networks(nodes, dict(zip(net["roi_clean"], net["network"])))
    a.output_dir.mkdir(parents=True, exist_ok=True)
    mapping.to_csv(a.output_dir / "final_nodes.csv", index=False)
    print(f"{len(fc)} subjects | {len(nodes)} nodes ({int(mapping.is_subfield.sum())} subfields)")
    print("Nodes per network:", mapping.groupby("network").size().to_dict())

    for cond in CONDITIONS:
        print(f"\n=== Condition: {cond} ({CONDITIONS[cond]}) ===")
        run_condition(fc, id_col, edge_cols, nodes, mapping, cond, a.output_dir / cond, a.n_jobs)
    print(f"\nFinished. Outputs in {a.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
