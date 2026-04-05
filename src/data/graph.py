"""Protein-protein interaction graph utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass
class PPIGraph:
    edges: pd.DataFrame
    nodes: Sequence[str]

    def to_edge_index(self) -> Tuple[np.ndarray, np.ndarray]:
        node_to_idx = {node: i for i, node in enumerate(self.nodes)}
        sources = self.edges["source"].map(node_to_idx.get).to_numpy()
        targets = self.edges["target"].map(node_to_idx.get).to_numpy()
        if np.any(pd.isna(sources)) or np.any(pd.isna(targets)):
            raise KeyError("Edges reference nodes not present in `nodes`.")
        edge_index = np.stack([sources, targets], axis=0).astype(np.int64)
        weights = self.edges["weight"].to_numpy(dtype=np.float32)
        return edge_index, weights


def load_ppi_edges(
    path: str | Path,
    min_score: Optional[float] = None,
    mapping: Optional[Mapping[str, str]] = None,
    sep: Optional[str] = None,
) -> pd.DataFrame:
    """Load STRING PPI edge list and optionally map node IDs."""
    df = pd.read_csv(path, sep=sep or r"\s+", header=0)
    expected_cols = {"protein1", "protein2", "combined_score"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(f"PPI file missing required columns: {expected_cols - set(df.columns)}")

    if mapping:
        df["protein1"] = df["protein1"].map(mapping)
        df["protein2"] = df["protein2"].map(mapping)
        df = df.dropna(subset=["protein1", "protein2"])

    if min_score is not None:
        df = df[df["combined_score"] >= min_score]

    df = df.rename(columns={"protein1": "source", "protein2": "target", "combined_score": "weight"})
    return df.reset_index(drop=True)


def build_ppi_graph(nodes: Sequence[str], edges: pd.DataFrame) -> PPIGraph:
    """Construct structured graph object."""
    missing = set(edges["source"]).union(edges["target"]).difference(nodes)
    if missing:
        raise KeyError(f"Edges reference unknown nodes: {list(missing)[:5]}")
    return PPIGraph(edges=edges, nodes=list(nodes))
