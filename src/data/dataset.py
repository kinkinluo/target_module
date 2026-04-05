"""High-level dataset assembly for protein graph RL pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .embeddings import EmbeddingTable, fuse_embeddings, load_embedding_table
from .graph import PPIGraph, build_ppi_graph, load_ppi_edges
from .id_map import IDMapping, load_id_mapping


@dataclass
class ProteinGraphDataset:
    node_ids: list[str]
    display_ids: list[str]
    features: np.ndarray
    modal_features: dict[str, np.ndarray]
    edge_index: np.ndarray
    edge_weight: np.ndarray
    fused_embeddings: pd.DataFrame
    graph: PPIGraph
    id_mapping: Optional[IDMapping] = None


def load_protein_graph_dataset(
    id_mapping_path: str | None,
    embedding_paths: Mapping[str, str | None],
    ppi_path: str,
    embedding_id_col: int | str = 0,
    sep: Optional[str] = None,
    min_score: Optional[float] = None,
    aligned_index_config: Optional[str | Mapping[str, object]] = None,
    map_ppi_ids: bool = False,
) -> ProteinGraphDataset:
    """Assemble fused embeddings and graph structure into a dataset object."""
    id_mapping = load_id_mapping(id_mapping_path) if id_mapping_path else None

    aligned_index: Optional[Sequence[str]] = None
    if aligned_index_config:
        aligned_index = _load_aligned_index(aligned_index_config)

    tables: list[EmbeddingTable] = []
    for modality, path in embedding_paths.items():
        if not path:
            continue
        use_aligned = False
        load_path = path
        if isinstance(path, Mapping):
            load_path = path.get("path")
            use_aligned = bool(path.get("use_aligned_index", False))
            if not load_path:
                continue
        index_override = aligned_index if use_aligned else None
        if use_aligned and index_override is None:
            raise ValueError("Use of aligned_index requested but no aligned index config provided.")
        tables.append(
            load_embedding_table(
                load_path,
                modality=modality,
                id_col=embedding_id_col,
                sep=sep,
                index_override=index_override,
            )
        )
    if not tables:
        raise ValueError("At least one embedding modality must be provided.")

    fused = fuse_embeddings(tables)

    ppi_mapping = id_mapping.to_dict() if (map_ppi_ids and id_mapping) else None
    edges = load_ppi_edges(ppi_path, min_score=min_score, mapping=ppi_mapping)
    edges = edges[edges["source"].isin(fused.index) & edges["target"].isin(fused.index)].reset_index(drop=True)

    nodes = fused.index.tolist()

    display_ids = nodes.copy()
    if id_mapping:
        name_from = id_mapping.to_name_dict()
        name_entry = id_mapping.entry_to_name_dict()
        from_to_entry = id_mapping.to_dict()
        mapped: list[str] = []
        for node in nodes:
            label = name_from.get(node)
            if not label:
                label = name_entry.get(node)
            if not label:
                entry = from_to_entry.get(node)
                if entry:
                    label = name_entry.get(entry)
            mapped.append(label if label else node)
        display_ids = mapped

    modal_features: dict[str, np.ndarray] = {}
    for table in tables:
        if not set(nodes).issubset(set(table.data.index)):
            missing = [node for node in nodes if node not in table.data.index]
            raise KeyError(f"模态 {table.modality} 缺失节点: {missing[:5]}{'...' if len(missing) > 5 else ''}")
        aligned = table.data.loc[nodes]
        modal_features[table.modality] = aligned.to_numpy(dtype=np.float32)

    graph = build_ppi_graph(nodes, edges)
    edge_index, edge_weight = graph.to_edge_index()

    features = fused.to_numpy(dtype=np.float32)
    return ProteinGraphDataset(
        node_ids=nodes,
        display_ids=display_ids,
        features=features,
        modal_features=modal_features,
        edge_index=edge_index,
        edge_weight=edge_weight,
        fused_embeddings=fused,
        graph=graph,
        id_mapping=id_mapping,
    )


def _load_aligned_index(config: str | Mapping[str, object]) -> Sequence[str]:
    if isinstance(config, Mapping):
        path = config.get("path")
        column = config.get("column", "string_net_ids")
        sep = config.get("sep", "\t")
    else:
        path = config
        column = "string_net_ids"
        sep = "\t"
    if not path:
        raise ValueError("aligned_index config requires 'path'.")
    df = pd.read_csv(path, sep=sep)
    if column not in df.columns:
        raise ValueError(f"Aligned index column {column} not found in {path}")
    return df[column].astype(str).tolist()
