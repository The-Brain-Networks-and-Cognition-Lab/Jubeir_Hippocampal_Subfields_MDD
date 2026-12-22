#!/usr/bin/env python3
# Connectivity strength between each subfield and each network
# Input:  data/fc_edges.csv, reference/HCP_to_network.csv, data/included_subjects_mdd.csv
# Output: results/network_strength/positive_only/ca1_network_strength_long.csv (all 12 subfields)
# Sums positive connections only for all subfield-network pairs

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd

MODE = "positive_only"
SEED_NODES = ["CA1_left", "CA1_right", "CA2_left", "CA2_right", "CA3_left", "CA3_right",
              "CA4_left", "CA4_right", "DG_right", "DG_left", "Subiculum_left", "Subiculum_right"]


def clean_name(name: str) -> str:
    """Normalize ROI labels so that punctuation and hemisphere words do not break the network lookup."""
    value = str(name).strip().lower()
    value = re.sub(r"^ctx\.(lh|rh)\.", "", value)
    value = re.sub(r"\b(left|right)\b", "", value)
    value = re.sub(r"_(left|right)$", "", value)
    value = re.sub(r"[\._\-]", "", value)
    return value.replace(" ", "")


def load_network_map(path: Path) -> Dict[str, str]:
    df = pd.read_csv(path)
    roi_col = next((c for c in ("ROI.name", "ROI.Name", "ROI", "roi", "roi_name") if c in df.columns), None)
    if roi_col is None or "network" not in df.columns:
        raise KeyError("Network map must contain an ROI name column (ROI.name) and a 'network' column.")
    lookup = df[[roi_col, "network"]].copy()
    lookup["roi_clean"] = lookup[roi_col].astype(str).map(clean_name)
    network_of: Dict[str, str] = {}
    for roi_clean, network in zip(lookup["roi_clean"], lookup["network"]):
        network_of.setdefault(roi_clean, network)                  # first network listed for each cleaned name
    return network_of


def seed_edges(edge_cols: Sequence[str], seed: str) -> List[tuple]:
    """(edge column, target ROI) for every edge with the seed on either side of '_TO_'."""
    out = []
    for col in edge_cols:
        src, tgt = col.split("_TO_", 1)
        if src.lower() == seed.lower():
            out.append((col, tgt))
        elif tgt.lower() == seed.lower():
            out.append((col, src))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Positive connectivity strength between each subfield and each network.")
    ap.add_argument("--fc-csv", type=Path, required=True)
    ap.add_argument("--network-map", type=Path, required=True)
    ap.add_argument("--include-ids", type=Path, required=True, help="CSV with a 'mdcid' column")
    ap.add_argument("--output-dir", type=Path, required=True)
    a = ap.parse_args()

    norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    fc_df = pd.read_csv(a.fc_csv)
    subject_col = "subject_id" if "subject_id" in fc_df.columns else "mdcid"
    fc_df["mdcid"] = norm(fc_df["mdcid"])
    fc_df[subject_col] = norm(fc_df[subject_col])
    include = set(norm(pd.read_csv(a.include_ids)["mdcid"]))
    missing = sorted(include - set(fc_df["mdcid"]))
    if missing:
        raise ValueError(f"Included subjects not found in the FC table: {missing}")
    fc_df = fc_df[fc_df["mdcid"].isin(include)].copy()

    network_of = load_network_map(a.network_map)
    all_edge_cols = [c for c in fc_df.columns if "_TO_" in c]
    edges_by_seed = {seed: seed_edges(all_edge_cols, seed) for seed in SEED_NODES}
    for seed, edges in edges_by_seed.items():
        if not edges:
            raise KeyError(f"No edges found for {seed}")
        unmapped = sorted({tgt for _, tgt in edges if clean_name(tgt) not in network_of})
        if unmapped:
            raise KeyError(f"Regions connected to {seed} that are not in the network map: {unmapped[:10]}")

    # As in the graph-metric scripts: a missing edge value stops the script
    used = sorted({col for edges in edges_by_seed.values() for col, _ in edges})
    fc_df[used] = fc_df[used].apply(pd.to_numeric, errors="coerce")
    n_missing = int(fc_df[used].isna().to_numpy().sum())
    if n_missing:
        raise ValueError(f"{n_missing} missing edge values among the subfield edges")

    rows = []
    for _, row in fc_df.iterrows():
        for seed in SEED_NODES:
            edge_df = pd.DataFrame({
                "network": [network_of[clean_name(tgt)] for _, tgt in edges_by_seed[seed]],
                "weight": [max(float(row[col]), 0.0) for col, _ in edges_by_seed[seed]],    # negative FC -> 0
            })
            summary = edge_df.groupby("network", as_index=False).agg(n_edges_total=("weight", "size"),
                                                                     strength_sum=("weight", "sum"))
            summary.insert(0, "mode", MODE)
            summary.insert(0, "seed", seed)
            summary.insert(0, "mdcid", str(row["mdcid"]))
            summary.insert(0, "subject_id", str(row[subject_col]))
            rows.append(summary)

    out_dir = a.output_dir / MODE
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(rows, ignore_index=True).to_csv(out_dir / "ca1_network_strength_long.csv", index=False)
    print(f"Finished. {len(fc_df)} subjects x {len(SEED_NODES)} subfields. Output in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
