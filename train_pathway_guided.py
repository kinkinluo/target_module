#!/usr/bin/env python3
"""Core training and module discovery utilities for the pathway-guided model."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.optim import Adam

from src.data.dataset import load_protein_graph_dataset
from src.models.fusion import MultiModalFusion
from src.utils.config import load_config

DEFAULT_HIDDEN_DIM = 128
DEFAULT_NUM_LAYERS = 3
DEFAULT_DROPOUT = 0.1
DEFAULT_TEMPERATURE = 0.1
DEFAULT_LR = 1e-3
DEFAULT_LAMBDA_CONTRAST = 0.5
DEFAULT_LAMBDA_PATHWAY = 0.1
DEFAULT_N_CLUSTERS = 200
DEFAULT_MIN_MODULE_SIZE = 5
DEFAULT_MAX_MODULE_SIZE = 100
DEFAULT_SCORE_THRESHOLD = 0.3
DEFAULT_MAX_PAIRS_PER_PATHWAY = 100


@dataclass
class LoadedArtifacts:
    config: dict
    dataset: object
    pathway_db: "PathwayDatabase"
    pascalx_scores: torch.Tensor


class PathwayDatabase:
    """Load KEGG pathway membership and construct supervision targets."""

    def __init__(self, pathway_dir: Path):
        self.pathways: Dict[str, Set[str]] = {}
        self.gene_to_pathways: Dict[str, List[str]] = {}
        self.pathway_list: List[str] = []
        self.pathway_to_idx: Dict[str, int] = {}
        self._load_pathways(pathway_dir)

    def _load_pathways(self, pathway_dir: Path) -> None:
        for filepath in sorted(pathway_dir.glob("*.txt")):
            pathway_id = filepath.stem
            genes: Set[str] = set()

            with open(filepath, "r", encoding="utf-8") as handle:
                for line in handle:
                    gene = line.strip().upper()
                    if not gene:
                        continue
                    genes.add(gene)
                    self.gene_to_pathways.setdefault(gene, []).append(pathway_id)

            if genes:
                self.pathways[pathway_id] = genes
                self.pathway_to_idx[pathway_id] = len(self.pathway_list)
                self.pathway_list.append(pathway_id)

        print(
            f"Loaded {len(self.pathways)} pathways, "
            f"{len(self.gene_to_pathways)} unique genes"
        )

    def get_positive_pairs(
        self,
        gene_list: List[str],
        max_pairs_per_pathway: int = DEFAULT_MAX_PAIRS_PER_PATHWAY,
    ) -> List[Tuple[int, int]]:
        gene_to_idx = {gene.upper(): idx for idx, gene in enumerate(gene_list)}
        pairs: List[Tuple[int, int]] = []

        for pathway_genes in self.pathways.values():
            valid_genes = [gene for gene in pathway_genes if gene in gene_to_idx]
            if len(valid_genes) < 2:
                continue

            pathway_pairs = [
                (gene_to_idx[g1], gene_to_idx[g2])
                for i, g1 in enumerate(valid_genes)
                for g2 in valid_genes[i + 1 :]
            ]
            if len(pathway_pairs) > max_pairs_per_pathway:
                pathway_pairs = random.sample(pathway_pairs, max_pairs_per_pathway)
            pairs.extend(pathway_pairs)

        print(f"Generated {len(pairs)} positive pairs from pathways")
        return pairs

    def get_membership_matrix(self, gene_list: List[str]) -> torch.Tensor:
        matrix = torch.zeros(len(gene_list), len(self.pathway_list), dtype=torch.float32)

        for row_idx, gene in enumerate(gene_list):
            for pathway_id in self.gene_to_pathways.get(gene.upper(), []):
                matrix[row_idx, self.pathway_to_idx[pathway_id]] = 1.0

        coverage = (matrix.sum(dim=1) > 0).float().mean()
        print(f"Pathway coverage: {coverage:.2%} genes have pathway annotation")
        return matrix


class SimplifiedGNNLayer(nn.Module):
    """Memory-efficient mean-aggregation GNN layer."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = DEFAULT_DROPOUT):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.linear_self = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        src, dst = edge_index[0], edge_index[1]

        h = self.linear(x)
        h_self = self.linear_self(x)
        h_src = h[src]

        degree = torch.zeros(num_nodes, device=x.device)
        degree.scatter_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
        degree = degree.clamp(min=1)

        agg = torch.zeros(num_nodes, h.size(1), device=x.device)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, h.size(1)), h_src)
        agg = agg / degree.unsqueeze(-1)

        out = self.layer_norm(h_self + agg)
        return self.dropout(F.relu(out))


class PathwayGuidedGNN(nn.Module):
    """Pathway-guided GNN with importance, pathway, and projection heads."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        num_layers: int = DEFAULT_NUM_LAYERS,
        num_pathways: int = 369,
        num_modalities: int = 3,
        dropout: float = DEFAULT_DROPOUT,
    ):
        super().__init__()

        self.fusion = MultiModalFusion(
            input_dim=input_dim,
            num_modalities=num_modalities,
            hidden_dim=hidden_dim,
            num_heads=4,
            num_layers=1,
            dropout=dropout,
        )
        self.gnn_layers = nn.ModuleList(
            [SimplifiedGNNLayer(hidden_dim, hidden_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.importance_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.pathway_head = nn.Linear(hidden_dim, num_pathways)
        self.projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
        )

    def forward(
        self,
        modal_features: Dict[str, torch.Tensor],
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        stacked = torch.stack(list(modal_features.values()), dim=1)
        fusion_output = self.fusion(stacked)
        x = fusion_output.fused

        for gnn in self.gnn_layers:
            x = F.relu(gnn(x, edge_index) + x)

        x = self.layer_norm(x)
        importance = self.importance_head(x).squeeze(-1)
        pathway_logits = self.pathway_head(x)
        projection = self.projection(x)
        return x, importance, pathway_logits, projection


class PathwayContrastiveLoss(nn.Module):
    """Sampled InfoNCE loss on pathway-positive pairs."""

    def __init__(self, temperature: float = DEFAULT_TEMPERATURE):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        embeddings: torch.Tensor,
        positive_pairs: List[Tuple[int, int]],
        num_negatives: int = 10,
    ) -> torch.Tensor:
        if not positive_pairs:
            return torch.tensor(0.0, device=embeddings.device)

        batch_size = min(1000, len(positive_pairs))
        sampled_pairs = random.sample(positive_pairs, batch_size)
        losses = []
        num_nodes = embeddings.size(0)

        for i, j in sampled_pairs:
            pos_sim = F.cosine_similarity(embeddings[i : i + 1], embeddings[j : j + 1], dim=1)
            pos_sim = pos_sim / self.temperature

            neg_indices = torch.randint(0, num_nodes, (num_negatives,), device=embeddings.device)
            neg_sim = F.cosine_similarity(
                embeddings[i : i + 1].expand(num_negatives, -1),
                embeddings[neg_indices],
                dim=1,
            )
            neg_sim = neg_sim / self.temperature

            logits = torch.cat([pos_sim, neg_sim])
            labels = torch.zeros(1, dtype=torch.long, device=embeddings.device)
            losses.append(F.cross_entropy(logits.unsqueeze(0), labels))

        return torch.stack(losses).mean()


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but unavailable; falling back to CPU")
        return "cpu"
    return requested


def prepare_model_inputs(data, device: str | torch.device) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    edge_index = torch.tensor(data.edge_index, dtype=torch.long, device=device)
    modal_features = {
        name: torch.tensor(values, dtype=torch.float32, device=device)
        for name, values in data.modal_features.items()
    }
    return edge_index, modal_features


def compute_pascalx_correlation(pred_scores: torch.Tensor, target_scores: torch.Tensor) -> float:
    mask = target_scores > 0
    if int(mask.sum()) <= 10:
        return 0.0
    corr = torch.corrcoef(torch.stack([pred_scores[mask], target_scores[mask]]))[0, 1].item()
    if np.isnan(corr):
        return 0.0
    return float(corr)


def load_pascalx_scores(filepath: Path, gene_list: List[str]) -> torch.Tensor:
    df = pd.read_csv(filepath)
    if "Gene" not in df.columns:
        df = df.rename(columns={"Entry Name": "Gene"})

    gene_to_score: Dict[str, float] = {}
    for _, row in df.iterrows():
        gene = str(row["Gene"]).strip().upper()
        pval = row.get("Community_Pvalue")
        if gene and not pd.isna(pval) and float(pval) > 0:
            gene_to_score[gene] = -np.log10(float(pval))

    scores = torch.tensor([gene_to_score.get(gene.upper(), 0.0) for gene in gene_list], dtype=torch.float32)
    if scores.max() > 0:
        scores = scores / scores.max() * 10.0

    print(
        f"PascalX scores: min={scores.min():.2f}, max={scores.max():.2f}, "
        f"mean={scores.mean():.2f}, coverage={(scores > 0).float().mean():.2%}"
    )
    return scores


def load_training_artifacts(
    config_path: Path,
    pathway_dir: Path,
    pascalx_path: Path,
) -> LoadedArtifacts:
    cfg = load_config(config_path)
    dataset = load_protein_graph_dataset(
        id_mapping_path=cfg["data"].get("id_mapping"),
        embedding_paths=cfg["data"].get("embeddings", {}),
        ppi_path=cfg["data"]["ppi_edges"],
        min_score=cfg["data"].get("min_score"),
        aligned_index_config=cfg["data"].get("aligned_index"),
    )
    pathway_db = PathwayDatabase(pathway_dir)
    pascalx_scores = load_pascalx_scores(pascalx_path, dataset.display_ids)
    return LoadedArtifacts(
        config=cfg,
        dataset=dataset,
        pathway_db=pathway_db,
        pascalx_scores=pascalx_scores,
    )


def build_model_from_dataset(
    dataset,
    pathway_db: PathwayDatabase,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    num_layers: int = DEFAULT_NUM_LAYERS,
    dropout: float = DEFAULT_DROPOUT,
) -> PathwayGuidedGNN:
    first_modality = next(iter(dataset.modal_features.values()))
    input_dim = first_modality.shape[1]
    return PathwayGuidedGNN(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_pathways=len(pathway_db.pathway_list),
        num_modalities=len(dataset.modal_features),
        dropout=dropout,
    )


def train_pathway_guided(
    model: PathwayGuidedGNN,
    data,
    pathway_db: PathwayDatabase,
    pascalx_scores: torch.Tensor,
    epochs: int = 100,
    lr: float = DEFAULT_LR,
    device: str = "cuda",
    lambda_contrast: float = DEFAULT_LAMBDA_CONTRAST,
    lambda_pathway: float = DEFAULT_LAMBDA_PATHWAY,
    temperature: float = DEFAULT_TEMPERATURE,
    max_pairs_per_pathway: int = DEFAULT_MAX_PAIRS_PER_PATHWAY,
) -> PathwayGuidedGNN:
    device = resolve_device(device)
    model = model.to(device)
    optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    contrast_loss_fn = PathwayContrastiveLoss(temperature=temperature)

    positive_pairs = pathway_db.get_positive_pairs(
        data.display_ids,
        max_pairs_per_pathway=max_pairs_per_pathway,
    )
    pathway_matrix = pathway_db.get_membership_matrix(data.display_ids).to(device)
    pascalx_scores = pascalx_scores.to(device)
    edge_index, modal_features = prepare_model_inputs(data, device)

    print(
        f"Starting training: epochs={epochs}, positive_pairs={len(positive_pairs)}, "
        f"lambda_contrast={lambda_contrast}, lambda_pathway={lambda_pathway}"
    )
    best_corr = 0.0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        _, importance, pathway_logits, projection = model(modal_features, edge_index)
        mask = pascalx_scores > 0
        loss_imp = F.mse_loss(importance[mask], pascalx_scores[mask]) if mask.any() else torch.tensor(0.0, device=device)
        loss_contrast = contrast_loss_fn(projection, positive_pairs, num_negatives=10)
        loss_pathway = F.binary_cross_entropy_with_logits(pathway_logits, pathway_matrix)
        loss = loss_imp + lambda_contrast * loss_contrast + lambda_pathway * loss_pathway

        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                _, pred_scores, _, _ = model(modal_features, edge_index)
            corr = compute_pascalx_correlation(pred_scores, pascalx_scores)
            best_corr = max(best_corr, corr)
            print(
                f"Epoch {epoch:4d} | loss={loss.item():.4f} | "
                f"imp={loss_imp.item():.4f} | cont={loss_contrast.item():.4f} | "
                f"path={loss_pathway.item():.4f} | corr={corr:.4f}"
            )

    print(f"Training complete. Best correlation: {best_corr:.4f}")
    return model


def annotate_module_pathways(
    genes: List[str],
    pathway_db: PathwayDatabase,
    top_k: int = 3,
) -> List[Tuple[str, float]]:
    gene_set = set(gene.upper() for gene in genes)
    overlaps = []

    for pathway_id, pathway_genes in pathway_db.pathways.items():
        overlap = len(gene_set & pathway_genes)
        if overlap == 0:
            continue
        ratio = overlap / len(gene_set)
        overlaps.append((pathway_id, ratio, overlap))

    overlaps.sort(key=lambda item: -item[1])
    return [(pathway_id, ratio) for pathway_id, ratio, _ in overlaps[:top_k]]


def discover_modules(
    model: PathwayGuidedGNN,
    data,
    pascalx_scores: torch.Tensor,
    pathway_db: PathwayDatabase,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    min_size: int = DEFAULT_MIN_MODULE_SIZE,
    max_size: int = DEFAULT_MAX_MODULE_SIZE,
    score_threshold: float = DEFAULT_SCORE_THRESHOLD,
    device: str = "cuda",
):
    device = resolve_device(device)
    model = model.to(device)
    model.eval()
    edge_index, modal_features = prepare_model_inputs(data, device)

    with torch.no_grad():
        embeddings, _, _, _ = model(modal_features, edge_index)
        embeddings = embeddings.cpu().numpy()

    labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(embeddings)

    clusters: Dict[int, List[int]] = {}
    for idx, label in enumerate(labels):
        clusters.setdefault(int(label), []).append(idx)

    filtered_modules = {}
    gene_list = data.display_ids
    score_array = pascalx_scores.cpu().numpy() if isinstance(pascalx_scores, torch.Tensor) else np.asarray(pascalx_scores)

    for module_id, nodes in clusters.items():
        size = len(nodes)
        if size < min_size or size > max_size:
            continue

        module_score = float(np.mean(score_array[nodes]))
        if module_score < score_threshold:
            continue

        filtered_modules[module_id] = {
            "nodes": nodes,
            "genes": [gene_list[node] for node in nodes],
            "score": module_score,
            "size": size,
        }

    for module in filtered_modules.values():
        module["pathways"] = annotate_module_pathways(module["genes"], pathway_db)

    print(
        f"Found {len(filtered_modules)} modules after filtering "
        f"(score >= {score_threshold}, size in [{min_size}, {max_size}])"
    )
    return filtered_modules


def format_module_rows(modules: Dict[int, Dict[str, object]]) -> List[Dict[str, object]]:
    rows = []
    for module_id, info in sorted(modules.items(), key=lambda item: -item[1]["score"]):
        pathways = info.get("pathways", [])
        rows.append(
            {
                "module_id": module_id,
                "size": info["size"],
                "score": round(float(info["score"]), 4),
                "top_pathway": pathways[0][0] if pathways else "",
                "pathway_overlap": round(float(pathways[0][1]), 4) if pathways else 0.0,
                "genes": ",".join(info["genes"]),
            }
        )
    return rows


def save_modules_tsv(modules: Dict[int, Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows = format_module_rows(modules)
    pd.DataFrame(rows).to_csv(output_path, sep="\t", index=False)


def print_top_modules(modules: Dict[int, Dict[str, object]], limit: int = 10) -> None:
    if not modules:
        print("No modules found with the current thresholds.")
        return

    print("Top modules:")
    for module_id, info in sorted(modules.items(), key=lambda item: -item[1]["score"])[:limit]:
        pathways = ", ".join(f"{pathway}({ratio:.0%})" for pathway, ratio in info.get("pathways", [])[:2])
        print(
            f"  Module {module_id}: score={info['score']:.2f}, "
            f"size={info['size']}, pathways=[{pathways}]"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the pathway-guided model and discover modules")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--pathway-dir", type=Path, default=Path("data/pathway_genes"))
    parser.add_argument("--pascalx", type=Path, default=Path("outputs/gene_pascalx_physchem_new.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pathway_guided"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--lambda-contrast", type=float, default=DEFAULT_LAMBDA_CONTRAST)
    parser.add_argument("--lambda-pathway", type=float, default=DEFAULT_LAMBDA_PATHWAY)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-pairs-per-pathway", type=int, default=DEFAULT_MAX_PAIRS_PER_PATHWAY)
    parser.add_argument("--n-clusters", type=int, default=DEFAULT_N_CLUSTERS)
    parser.add_argument("--min-module-size", type=int, default=DEFAULT_MIN_MODULE_SIZE)
    parser.add_argument("--max-module-size", type=int, default=DEFAULT_MAX_MODULE_SIZE)
    parser.add_argument("--score-threshold", type=float, default=DEFAULT_SCORE_THRESHOLD)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    artifacts = load_training_artifacts(
        config_path=args.config,
        pathway_dir=args.pathway_dir,
        pascalx_path=args.pascalx,
    )
    dataset = artifacts.dataset

    print(f"Nodes: {len(dataset.display_ids):,}")
    print(f"Edges: {dataset.edge_index.shape[1]:,}")
    print(f"Modalities: {list(dataset.modal_features.keys())}")

    model = build_model_from_dataset(
        dataset,
        artifacts.pathway_db,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    )
    model = train_pathway_guided(
        model=model,
        data=dataset,
        pathway_db=artifacts.pathway_db,
        pascalx_scores=artifacts.pascalx_scores,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
        lambda_contrast=args.lambda_contrast,
        lambda_pathway=args.lambda_pathway,
        temperature=args.temperature,
        max_pairs_per_pathway=args.max_pairs_per_pathway,
    )

    modules = discover_modules(
        model=model,
        data=dataset,
        pascalx_scores=artifacts.pascalx_scores,
        pathway_db=artifacts.pathway_db,
        n_clusters=args.n_clusters,
        min_size=args.min_module_size,
        max_size=args.max_module_size,
        score_threshold=args.score_threshold,
        device=device,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    module_file = args.output_dir / "modules.tsv"
    save_modules_tsv(modules, module_file)

    print(f"Results saved to {args.output_dir}")
    print(f"  Modules: {module_file}")
    print_top_modules(modules)


if __name__ == "__main__":
    main()
