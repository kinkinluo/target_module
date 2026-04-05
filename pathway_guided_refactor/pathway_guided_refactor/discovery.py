from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.cluster import KMeans

from .data import PathwayDatabase


def annotate_module_pathways(
    genes: List[str],
    pathway_db: PathwayDatabase,
    top_k: int = 3,
) -> List[Tuple[str, float]]:
    gene_set = set(g.upper() for g in genes)
    overlaps: List[Tuple[str, float, int]] = []

    for pathway_id, members in pathway_db.pathways.items():
        overlap = len(gene_set & members)
        if overlap == 0:
            continue
        ratio = overlap / len(gene_set)
        overlaps.append((pathway_id, ratio, overlap))

    overlaps.sort(key=lambda x: -x[1])
    return [(p, r) for p, r, _ in overlaps[:top_k]]


def discover_modules(
    model,
    data,
    pascalx_scores: torch.Tensor,
    pathway_db: PathwayDatabase,
    n_clusters: int,
    min_size: int,
    max_size: int,
    score_threshold: float,
    device: str = "cuda",
) -> Dict[int, Dict]:
    modules, _, _ = discover_modules_with_labels(
        model=model,
        data=data,
        pascalx_scores=pascalx_scores,
        pathway_db=pathway_db,
        n_clusters=n_clusters,
        min_size=min_size,
        max_size=max_size,
        score_threshold=score_threshold,
        device=device,
    )
    return modules


def discover_modules_with_labels(
    model,
    data,
    pascalx_scores: torch.Tensor,
    pathway_db: PathwayDatabase,
    n_clusters: int,
    min_size: int,
    max_size: int,
    score_threshold: float,
    device: str = "cuda",
) -> tuple[Dict[int, Dict], np.ndarray, np.ndarray]:
    model.eval()
    edge_index = torch.tensor(data.edge_index, dtype=torch.long).to(device)
    modal_features = {
        k: torch.tensor(v, dtype=torch.float32).to(device)
        for k, v in data.modal_features.items()
    }

    with torch.no_grad():
        embeddings, pred_scores, pathway_logits, _ = model(modal_features, edge_index)
        embeddings = embeddings.cpu().numpy()
        pred_scores = pred_scores.cpu().numpy()
        pathway_logits = torch.sigmoid(pathway_logits).cpu().numpy()

    print(f"[Discover] Clustering with k={n_clusters}")
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)

    modules: Dict[int, Dict] = {}
    for idx, label in enumerate(labels):
        modules.setdefault(label, []).append(idx)

    filtered: Dict[int, Dict] = {}
    gene_list = data.display_ids

    for mid, nodes in modules.items():
        size = len(nodes)
        if size < min_size or size > max_size:
            continue
        module_score = float(np.mean([pascalx_scores[n].item() for n in nodes]))
        if module_score < score_threshold:
            continue
        genes = [gene_list[n] for n in nodes]
        filtered[mid] = {
            "nodes": nodes,
            "genes": genes,
            "score": module_score,
            "size": size,
        }

    for mid, module in filtered.items():
        module["pathways"] = annotate_module_pathways(module["genes"], pathway_db)

    print(f"[Discover] {len(filtered)} modules kept "
          f"(score>={score_threshold}, size in [{min_size}, {max_size}])")
    return filtered, labels, pred_scores
