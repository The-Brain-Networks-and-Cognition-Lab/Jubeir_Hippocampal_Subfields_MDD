#!/usr/bin/env python3
# Graph metrics using the whole hippocampus instead of subfields (for Supplementary Table 9)
# Input:  data/fc_edges_whole_hippocampus.csv, reference/HCP_to_network.csv, data/included_subjects_mdd.csv
# Output: results/graph_metrics_whole_hippocampus/
# Negative connections set to 0 as in the main analysis. In the network map the whole-hippocampus ROIs
# belong to the Subcortical network, so they share that module for the participation coefficient.

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import bct
from bct.algorithms import distance
import numpy as np
import pandas as pd

CONDITION = "zero_negative"
METRIC_ORDER = ["strength", "clustering_coefficient", "closeness_centrality", "betweenness_centrality",
                "participation_coefficient", "eigenvector_centrality"]


def clean_name(name: str) -> str:
    value = str(name).strip().lower()
    value = re.sub(r"^ctx\.(lh|rh)\.", r"\1.", value)
    value = re.sub(r"[\._\-]", "", value)
    return value.replace(" ", "")


def is_subfield_label(label: str) -> bool:
    """True for the hippocampal ROIs (here the whole-hippocampus ROIs) whose metrics are tested."""
    cleaned = clean_name(label)
    return "hippocampus" in cleaned or cleaned.startswith("dg") or cleaned.startswith("subiculum") or "dentategyrus" in cleaned


def infer_subject_id_column(df: pd.DataFrame) -> str:
    for candidate in ("subject_id", "mdcid", "subject", "subj_id", "participant_id", "id"):
        if candidate in df.columns:
            return candidate
    raise KeyError("Could not find a subject ID column in the FC table.")


def infer_fc_edge_columns(df: pd.DataFrame) -> List[str]:
    edge_cols = [c for c in df.columns if "_TO_" in c]
    if not edge_cols:
        raise KeyError("No FC edge columns were found. Expected columns containing '_TO_'.")
    return edge_cols


def split_edge_name(edge_col: str) -> Tuple[str, str]:
    return tuple(edge_col.split("_TO_", 1))


def load_network_map(path: Path) -> Dict[str, str]:
    net_df = pd.read_csv(path)
    roi_col = next((c for c in ["ROI.name", "ROI.Name", "ROI", "roi_clean"] if c in net_df.columns), None)
    if not roi_col or "network" not in net_df.columns:
        raise KeyError("Network map must contain an ROI name column ('ROI.name') and a 'network' column.")
    return dict(zip(net_df[roi_col].astype(str).str.strip(), net_df["network"]))


def map_nodes_to_networks(nodes: Sequence[str], lookup: Dict[str, str]) -> pd.DataFrame:
    # Second lookup with hyphens read as dots, for names written either way (e.g. Left-Hippocampus / Left.Hippocampus) given inconsistent naming between HCP and FS
    normalized_lookup = {k.replace("-", "."): v for k, v in lookup.items()}
    rows = []
    for node in nodes:
        node_str = str(node).strip()
        if node_str in lookup:
            network = lookup[node_str]
        elif node_str.replace("-", ".") in normalized_lookup:
            network = normalized_lookup[node_str.replace("-", ".")]
        else:
            raise KeyError(f"Node '{node_str}' was not found in the network map.")
        rows.append({"roi": node_str, "roi_clean": clean_name(node_str), "network": network,
                     "is_subfield": is_subfield_label(node_str)})
    return pd.DataFrame(rows)


def build_module_vector(nodes: Sequence[str], mapping_df: pd.DataFrame) -> np.ndarray:
    node_to_network = dict(zip(mapping_df["roi"], mapping_df["network"]))
    labels = [node_to_network[node] for node in nodes]
    label_to_id = {label: idx + 1 for idx, label in enumerate(sorted(set(labels)))}
    return np.asarray([label_to_id[label] for label in labels], dtype=int)


def compute_closeness(spd: np.ndarray) -> np.ndarray:
    """1 / sum of shortest-path distances to the regions reachable from each node; NaN if none is reachable."""
    reachable = (spd > 0) & np.isfinite(spd)
    sum_dist = np.sum(np.where(reachable, spd, 0), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        closeness = 1.0 / sum_dist
    closeness[~np.any(reachable, axis=1)] = np.nan
    return closeness


def build_adjacency(row: pd.Series, node_to_idx: Dict[str, int], edge_cols: Sequence[str]) -> np.ndarray:
    """Weights = FC; negative values set to 0 (no edge)."""
    n = len(node_to_idx)
    W = np.zeros((n, n), dtype=float)
    for col in edge_cols:
        n1, n2 = split_edge_name(col)
        value = float(row[col])
        value = value if value > 0 else 0.0
        i, j = node_to_idx[n1], node_to_idx[n2]
        W[i, j] = value
        W[j, i] = value
    np.fill_diagonal(W, 0.0)
    return W


def compute_subject_metrics(W: np.ndarray, ci: np.ndarray) -> Dict[str, np.ndarray]:
    L = np.zeros_like(W)                               # lengths = 1/weight; 0 = no edge
    positive = W > 0
    L[positive] = 1.0 / W[positive]
    spd, _ = distance.distance_wei(L)
    return {
        "strength": np.asarray(bct.strengths_und(W)).reshape(-1),
        "clustering_coefficient": np.asarray(bct.clustering_coef_wu(W)).reshape(-1),
        "closeness_centrality": compute_closeness(spd),
        "betweenness_centrality": np.asarray(bct.betweenness_wei(L)).reshape(-1),
        "participation_coefficient": np.asarray(bct.participation_coef(W, ci, degree="undirected")).reshape(-1),
        "eigenvector_centrality": np.asarray(bct.eigenvector_centrality_und(W)).reshape(-1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Graph metrics with whole-hippocampus ROIs in place of the subfields.")
    ap.add_argument("--fc-csv", type=Path, default=Path("data/fc_edges_whole_hippocampus.csv"))
    ap.add_argument("--network-map", type=Path, default=Path("reference/HCP_to_network.csv"))
    ap.add_argument("--include-ids", type=Path, required=True, help="CSV with a 'mdcid' column")
    ap.add_argument("--output-dir", type=Path, default=Path("results/graph_metrics_whole_hippocampus"))
    a = ap.parse_args()

    fc_df = pd.read_csv(a.fc_csv)
    subject_col = infer_subject_id_column(fc_df)
    norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    fc_df[subject_col] = norm(fc_df[subject_col])
    include = set(norm(pd.read_csv(a.include_ids)["mdcid"]))
    missing = sorted(include - set(fc_df[subject_col]))
    if missing:
        raise ValueError(f"Included subjects not found in the FC table: {missing}")
    fc_df = fc_df[fc_df[subject_col].isin(include)].copy()

    # As in 01_compute_graph_metrics.py: a missing edge value stops the script
    edge_cols = infer_fc_edge_columns(fc_df)
    fc_df[edge_cols] = fc_df[edge_cols].apply(pd.to_numeric, errors="coerce")
    nan_left = int(fc_df[edge_cols].isna().to_numpy().sum())
    if nan_left:
        who = fc_df.loc[fc_df[edge_cols].isna().any(axis=1), subject_col].tolist()
        raise ValueError(f"{nan_left} missing edge values for subjects {who[:10]}")
    nodes = sorted({nd for c in edge_cols for nd in split_edge_name(c)})
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    mapping_df = map_nodes_to_networks(nodes, load_network_map(a.network_map))
    ci = build_module_vector(nodes, mapping_df)
    print(f"{len(fc_df)} subjects | {len(nodes)} nodes")

    frames, summary = [], []
    for k, (_, row) in enumerate(fc_df.iterrows(), 1):
        sid = str(row[subject_col])
        W = build_adjacency(row, node_to_idx, edge_cols)
        res = compute_subject_metrics(W, ci)
        d = mapping_df[["roi", "roi_clean", "network", "is_subfield"]].copy()
        d.insert(0, "condition", CONDITION)
        d.insert(0, "subject_id", sid)
        for m in METRIC_ORDER:
            d[m] = res[m]
        frames.append(d)
        summary.append({"subject_id": sid, "condition": CONDITION,
                        "nonzero_edges": int(np.count_nonzero(np.triu(W, k=1))),
                        "positive_edge_sum": float(W[np.triu_indices_from(W, k=1)].sum())})
        if k % 5 == 0:
            print(f"  {k}/{len(fc_df)} subjects", flush=True)

    out_dir = a.output_dir / CONDITION
    out_dir.mkdir(parents=True, exist_ok=True)
    all_nodes = pd.concat(frames, ignore_index=True)
    all_nodes.to_csv(out_dir / "all_node_metrics_long.csv", index=False)
    all_nodes.loc[all_nodes["is_subfield"]].to_csv(out_dir / "hippocampal_subfield_node_metrics_long.csv", index=False)
    pd.DataFrame(summary).to_csv(out_dir / "subject_metric_summary.csv", index=False)
    print(f"\nFinished. Outputs in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
