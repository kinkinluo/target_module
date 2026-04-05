from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import Adam

from src.data.dataset import load_protein_graph_dataset
from src.utils.config import load_config

from .config import ExperimentConfig
from .data import PathwayDatabase, load_pascalx_scores
from .discovery import discover_modules_with_labels
from .losses import PathwayContrastiveLoss
from .model import PathwayGuidedGNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TrainingMonitor:
    """Lightweight metric tracker."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.history = {
            "epoch": [],
            "loss_total": [],
            "loss_importance": [],
            "loss_contrast": [],
            "loss_pathway": [],
            "correlation": [],
            "learning_rate": [],
        }
        self.best_corr = -1.0
        self.best_epoch = 0

    def log(self, epoch: int, losses: Dict[str, float], correlation: float, lr: float) -> None:
        self.history["epoch"].append(epoch)
        self.history["loss_total"].append(losses["total"])
        self.history["loss_importance"].append(losses["importance"])
        self.history["loss_contrast"].append(losses["contrast"])
        self.history["loss_pathway"].append(losses["pathway"])
        self.history["correlation"].append(correlation)
        self.history["learning_rate"].append(lr)

        if correlation > self.best_corr:
            self.best_corr = correlation
            self.best_epoch = epoch

    def save(self) -> None:
        df = pd.DataFrame(self.history)
        df.to_csv(self.output_dir / "training_history.csv", index=False)


class PathwayTrainer:
    """Orchestrates training and module discovery."""

    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "checkpoints").mkdir(exist_ok=True)
        set_seed(cfg.seed)

    def _build_dataset(self):
        data_cfg = load_config(self.cfg.config_path)
        embedding_paths = data_cfg["data"].get("embeddings", {})
        if not isinstance(embedding_paths, dict):
            raise ValueError("config[data][embeddings] must be a mapping of modality -> path config")

        if self.cfg.modalities:
            requested = [m.strip() for m in self.cfg.modalities.split(",") if m.strip()]
            if not requested:
                raise ValueError("--modalities was provided but no valid modalities were parsed.")
            missing = [m for m in requested if m not in embedding_paths]
            if missing:
                available = ", ".join(sorted(embedding_paths.keys()))
                raise ValueError(f"Unknown modalities: {missing}. Available: {available}")
            embedding_paths = {m: embedding_paths[m] for m in requested}

        dataset = load_protein_graph_dataset(
            id_mapping_path=data_cfg["data"].get("id_mapping"),
            embedding_paths=embedding_paths,
            ppi_path=data_cfg["data"]["ppi_edges"],
            min_score=data_cfg["data"].get("min_score"),
            aligned_index_config=data_cfg["data"].get("aligned_index"),
        )
        return dataset

    def _write_config(self) -> None:
        with open(self.output_dir / "config.json", "w") as f:
            json.dump(self.cfg.to_dict(), f, indent=2, default=str)

    def train(self) -> Tuple[PathwayGuidedGNN, Dict, TrainingMonitor]:
        print("=" * 80)
        print("Pathway-Guided Training (refactored)")
        print("=" * 80)

        dataset = self._build_dataset()
        print(f"[Data] Nodes={len(dataset.display_ids):,} Edges={dataset.edge_index.shape[1]:,} "
              f"Modalities={list(dataset.modal_features.keys())}")

        pathway_db = PathwayDatabase(self.cfg.pathway_dir)
        pascalx_scores = load_pascalx_scores(self.cfg.pascalx_path, dataset.display_ids)

        # Model
        input_dim = list(dataset.modal_features.values())[0].shape[1]
        model = PathwayGuidedGNN(
            input_dim=input_dim,
            hidden_dim=self.cfg.hidden_dim,
            num_layers=self.cfg.num_layers,
            num_pathways=len(pathway_db.pathway_list),
            num_modalities=len(dataset.modal_features),
            dropout=self.cfg.dropout,
            fusion_type=self.cfg.fusion_type,
        )
        device = torch.device(self.cfg.device if torch.cuda.is_available() or self.cfg.device == "cpu" else "cpu")
        model = model.to(device)

        optimizer = Adam(model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        contrast_loss_fn = PathwayContrastiveLoss(temperature=self.cfg.temperature)
        monitor = TrainingMonitor(self.output_dir)

        gene_list = dataset.display_ids
        positive_pairs = pathway_db.get_positive_pairs(
            gene_list,
            max_pairs_per_pathway=self.cfg.max_pairs_per_pathway,
            seed=self.cfg.seed,
        )
        pathway_matrix = pathway_db.get_membership_matrix(gene_list).to(device)
        pascalx_scores = pascalx_scores.to(device)
        edge_index = torch.tensor(dataset.edge_index, dtype=torch.long).to(device)
        modal_features = {
            k: torch.tensor(v, dtype=torch.float32).to(device)
            for k, v in dataset.modal_features.items()
        }

        best_state = None
        self._write_config()

        for epoch in range(self.cfg.epochs):
            model.train()
            optimizer.zero_grad()

            _, importance, pathway_logits, projection = model(modal_features, edge_index)

            mask = pascalx_scores > 0
            loss_imp = F.mse_loss(importance[mask], pascalx_scores[mask]) if mask.sum() > 0 else torch.tensor(
                0.0, device=device
            )
            loss_contrast = contrast_loss_fn(projection, positive_pairs)

            pathway_mask = pathway_matrix.sum(dim=1) > 0
            loss_pathway = (
                F.binary_cross_entropy_with_logits(pathway_logits[pathway_mask], pathway_matrix[pathway_mask])
                if pathway_mask.sum() > 0
                else torch.tensor(0.0, device=device)
            )

            loss = loss_imp + self.cfg.lambda_contrast * loss_contrast + self.cfg.lambda_pathway * loss_pathway
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            with torch.no_grad():
                if mask.sum() > 10:
                    corr = torch.corrcoef(torch.stack([importance[mask], pascalx_scores[mask]]))[0, 1].item()
                    if np.isnan(corr):
                        corr = 0.0
                else:
                    corr = 0.0

            losses = {
                "total": loss.item(),
                "importance": loss_imp.item(),
                "contrast": loss_contrast.item(),
                "pathway": loss_pathway.item(),
            }
            lr = optimizer.param_groups[0]["lr"]
            monitor.log(epoch, losses, corr, lr)

            if epoch % self.cfg.log_interval == 0 or epoch == self.cfg.epochs - 1:
                print(
                    f"Epoch {epoch:4d} | Loss={loss.item():.4f} "
                    f"Imp={loss_imp.item():.4f} Cont={loss_contrast.item():.4f} "
                    f"Path={loss_pathway.item():.4f} Corr={corr:.4f}"
                )

            if corr >= monitor.best_corr:
                best_state = model.state_dict()

            if (epoch + 1) % self.cfg.checkpoint_every == 0:
                ckpt = {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "monitor": monitor.history,
                }
                torch.save(ckpt, self.output_dir / "checkpoints" / f"checkpoint_epoch_{epoch+1}.pt")

        print(f"[Train] Best corr={monitor.best_corr:.4f} @ epoch {monitor.best_epoch}")
        monitor.save()

        if best_state is not None:
            model.load_state_dict(best_state)
            torch.save(model.state_dict(), self.output_dir / "best_model.pt")

        pascalx_scores_cpu = pascalx_scores.detach().cpu()
        modules, labels, pred_scores = discover_modules_with_labels(
            model=model,
            data=dataset,
            pascalx_scores=pascalx_scores_cpu,
            pathway_db=pathway_db,
            n_clusters=self.cfg.n_clusters,
            min_size=self.cfg.min_module_size,
            max_size=self.cfg.max_module_size,
            score_threshold=self.cfg.score_threshold,
            device=str(device),
        )

        self._save_cluster_labels(dataset, labels, pred_scores, pascalx_scores_cpu)

        if modules:
            self._save_modules(modules)
        else:
            print("[Discover] No modules met the thresholds.")

        return model, modules, monitor

    def _save_cluster_labels(
        self,
        dataset,
        labels: np.ndarray,
        pred_scores: np.ndarray,
        pascalx_scores: torch.Tensor,
    ) -> None:
        """Save per-node cluster assignment to help post-hoc filtering on node lists."""
        if len(labels) != len(dataset.display_ids):
            raise ValueError("labels length does not match dataset size")
        if len(pred_scores) != len(dataset.display_ids):
            raise ValueError("pred_scores length does not match dataset size")
        if pascalx_scores.numel() != len(dataset.display_ids):
            raise ValueError("pascalx_scores length does not match dataset size")

        out_path = self.output_dir / "cluster_labels.tsv"
        df = pd.DataFrame(
            {
                "node_idx": np.arange(len(labels), dtype=int),
                "node_id": list(getattr(dataset, "node_ids", [])) or ["" for _ in range(len(labels))],
                "display_id": dataset.display_ids,
                "cluster_id": labels.astype(int),
                "pred_importance": pred_scores,
                "pascalx_score": pascalx_scores.numpy(),
            }
        )
        df.to_csv(out_path, sep="\t", index=False)
        print(f"[Discover] Saved cluster labels to {out_path}")

    def _save_modules(self, modules: Dict[int, Dict]) -> None:
        module_file = self.output_dir / "modules.tsv"
        with open(module_file, "w") as f:
            f.write("module_id\tsize\tscore\ttop_pathway\tpathway_overlap\tgenes\n")
            for mid, info in sorted(modules.items(), key=lambda x: -x[1]["score"]):
                pathway_str = info["pathways"][0][0] if info["pathways"] else "none"
                overlap_str = f"{info['pathways'][0][1]:.2f}" if info["pathways"] else "0"
                genes_str = ",".join(info["genes"])
                f.write(
                    f"{mid}\t{info['size']}\t{info['score']:.4f}\t"
                    f"{pathway_str}\t{overlap_str}\t{genes_str}\n"
                )

        print(f"[Discover] Saved modules to {module_file}")
