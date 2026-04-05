#!/usr/bin/env python3
"""Monitored training runner for the pathway-guided model."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from train_pathway_guided import (
    DEFAULT_DROPOUT,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_LAMBDA_CONTRAST,
    DEFAULT_LAMBDA_PATHWAY,
    DEFAULT_MAX_MODULE_SIZE,
    DEFAULT_MAX_PAIRS_PER_PATHWAY,
    DEFAULT_MIN_MODULE_SIZE,
    DEFAULT_N_CLUSTERS,
    DEFAULT_NUM_LAYERS,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_TEMPERATURE,
    PathwayContrastiveLoss,
    build_model_from_dataset,
    compute_pascalx_correlation,
    discover_modules,
    load_training_artifacts,
    prepare_model_inputs,
    print_top_modules,
    resolve_device,
    save_modules_tsv,
)


class TrainingMonitor:
    """Store per-epoch metrics and save plots/history."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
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

    def plot_curves(self) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        epochs = self.history["epoch"]

        axes[0, 0].plot(epochs, self.history["loss_total"], linewidth=2, label="Total loss")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].set_title("Total loss")
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()

        axes[0, 1].plot(epochs, self.history["loss_importance"], linewidth=2, label="Importance")
        axes[0, 1].plot(epochs, self.history["loss_contrast"], linewidth=2, label="Contrastive")
        axes[0, 1].plot(epochs, self.history["loss_pathway"], linewidth=2, label="Pathway")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Loss")
        axes[0, 1].set_title("Loss components")
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()

        axes[1, 0].plot(epochs, self.history["correlation"], linewidth=2)
        axes[1, 0].axhline(
            y=self.best_corr,
            color="r",
            linestyle="--",
            alpha=0.5,
            label=f"Best: {self.best_corr:.4f} @ epoch {self.best_epoch}",
        )
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Correlation")
        axes[1, 0].set_title("PascalX correlation")
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].legend()

        axes[1, 1].plot(epochs, self.history["learning_rate"], linewidth=2)
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("Learning rate")
        axes[1, 1].set_title("LR schedule")
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.output_dir / "training_curves.png", dpi=150)
        plt.close()

    def save_history(self) -> None:
        pd.DataFrame(self.history).to_csv(self.output_dir / "training_history.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pathway-guided training with monitoring and checkpointing")
    parser.add_argument("--config-path", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--pathway-dir", type=Path, default=Path("data/pathway_genes"))
    parser.add_argument("--pascalx-path", type=Path, default=Path("outputs/gene_pascalx_physchem_new.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pathway_guided"))
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--lambda-contrast", type=float, default=DEFAULT_LAMBDA_CONTRAST)
    parser.add_argument("--lambda-pathway", type=float, default=DEFAULT_LAMBDA_PATHWAY)
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-pairs-per-pathway", type=int, default=DEFAULT_MAX_PAIRS_PER_PATHWAY)
    parser.add_argument("--n-clusters", type=int, default=DEFAULT_N_CLUSTERS)
    parser.add_argument("--min-module-size", type=int, default=DEFAULT_MIN_MODULE_SIZE)
    parser.add_argument("--max-module-size", type=int, default=DEFAULT_MAX_MODULE_SIZE)
    parser.add_argument("--score-threshold", type=float, default=DEFAULT_SCORE_THRESHOLD)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def build_run_config(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "config_path": args.config_path,
        "pathway_dir": args.pathway_dir,
        "pascalx_path": args.pascalx_path,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "epochs": args.epochs,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "lambda_contrast": args.lambda_contrast,
        "lambda_pathway": args.lambda_pathway,
        "temperature": args.temperature,
        "max_pairs_per_pathway": args.max_pairs_per_pathway,
        "n_clusters": args.n_clusters,
        "min_module_size": args.min_module_size,
        "max_module_size": args.max_module_size,
        "score_threshold": args.score_threshold,
        "device": resolve_device(args.device),
        "save_every": args.save_every,
    }


def to_jsonable(config: Dict[str, Any]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {}
    for key, value in config.items():
        payload[key] = str(value) if isinstance(value, Path) else value
    return payload


def print_run_summary(config: Dict[str, Any], artifacts) -> None:
    dataset = artifacts.dataset
    valid_mask = artifacts.pascalx_scores > 0
    valid_scores = artifacts.pascalx_scores[valid_mask]

    print("Pathway-guided training")
    print(f"  device: {config['device']}")
    print(f"  epochs: {config['epochs']}")
    print(f"  hidden_dim: {config['hidden_dim']}")
    print(f"  num_layers: {config['num_layers']}")
    print(f"  nodes: {len(dataset.display_ids):,}")
    print(f"  edges: {dataset.edge_index.shape[1]:,}")
    print(f"  modalities: {list(dataset.modal_features.keys())}")
    print(f"  pathways: {len(artifacts.pathway_db.pathways):,}")
    if len(valid_scores) > 0:
        print(
            f"  PascalX coverage: {valid_mask.sum().item() / len(dataset.display_ids):.2%} | "
            f"range=[{valid_scores.min():.2f}, {valid_scores.max():.2f}] | "
            f"mean={valid_scores.mean():.2f}"
        )


def save_checkpoint(
    checkpoint_dir: Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: Adam,
    monitor: TrainingMonitor,
) -> None:
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "monitor_history": monitor.history,
    }
    torch.save(checkpoint, checkpoint_dir / f"checkpoint_epoch_{epoch + 1}.pt")


def train_with_monitoring(
    config: Dict[str, Any],
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(to_jsonable(config), handle, indent=2)

    artifacts = load_training_artifacts(
        config_path=config["config_path"],
        pathway_dir=config["pathway_dir"],
        pascalx_path=config["pascalx_path"],
    )
    print_run_summary(config, artifacts)

    device = torch.device(config["device"])
    dataset = artifacts.dataset
    pathway_db = artifacts.pathway_db
    pascalx_scores = artifacts.pascalx_scores.to(device)

    model = build_model_from_dataset(
        dataset,
        pathway_db,
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)
    num_params = sum(param.numel() for param in model.parameters() if param.requires_grad)
    print(f"  trainable parameters: {num_params:,}")

    positive_pairs = pathway_db.get_positive_pairs(
        dataset.display_ids,
        max_pairs_per_pathway=config["max_pairs_per_pathway"],
    )
    pathway_matrix = pathway_db.get_membership_matrix(dataset.display_ids).to(device)
    edge_index, modal_features = prepare_model_inputs(dataset, device)

    optimizer = Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=config["epochs"],
        eta_min=config["lr"] * 0.01,
    )
    contrastive_loss_fn = PathwayContrastiveLoss(temperature=config["temperature"])
    monitor = TrainingMonitor(output_dir)
    best_model_state = None

    progress = tqdm(range(config["epochs"]), desc="Training")
    for epoch in progress:
        model.train()
        optimizer.zero_grad()

        _, importance, pathway_logits, projection = model(modal_features, edge_index)
        mask = pascalx_scores > 0
        loss_imp = F.mse_loss(importance[mask], pascalx_scores[mask]) if mask.any() else torch.tensor(0.0, device=device)
        loss_contrast = contrastive_loss_fn(projection, positive_pairs)
        pathway_mask = pathway_matrix.sum(dim=1) > 0
        loss_pathway = (
            F.binary_cross_entropy_with_logits(pathway_logits[pathway_mask], pathway_matrix[pathway_mask])
            if pathway_mask.any()
            else torch.tensor(0.0, device=device)
        )
        loss = (
            loss_imp
            + config["lambda_contrast"] * loss_contrast
            + config["lambda_pathway"] * loss_pathway
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        corr = compute_pascalx_correlation(importance.detach(), pascalx_scores)
        losses = {
            "total": float(loss.item()),
            "importance": float(loss_imp.item()),
            "contrast": float(loss_contrast.item()),
            "pathway": float(loss_pathway.item()),
        }
        monitor.log(epoch, losses, corr, scheduler.get_last_lr()[0])
        progress.set_postfix(loss=f"{loss.item():.4f}", corr=f"{corr:.4f}", best=f"{monitor.best_corr:.4f}")

        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch == config["epochs"] - 1:
            print(
                f"Epoch {epoch:5d} | total={loss.item():.4f} | imp={loss_imp.item():.4f} | "
                f"cont={loss_contrast.item():.4f} | path={loss_pathway.item():.4f} | corr={corr:.4f}"
            )

        if corr >= monitor.best_corr:
            best_model_state = copy.deepcopy(model.state_dict())

        if (epoch + 1) % config["save_every"] == 0:
            save_checkpoint(checkpoint_dir, epoch, model, optimizer, monitor)
            monitor.plot_curves()

    monitor.plot_curves()
    monitor.save_history()

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    torch.save(model.state_dict(), output_dir / "best_model.pt")

    modules = discover_modules(
        model=model,
        data=dataset,
        pascalx_scores=artifacts.pascalx_scores,
        pathway_db=pathway_db,
        n_clusters=config["n_clusters"],
        min_size=config["min_module_size"],
        max_size=config["max_module_size"],
        score_threshold=config["score_threshold"],
        device=config["device"],
    )
    if modules:
        save_modules_tsv(modules, output_dir / "modules.tsv")

    return model, modules, monitor


def main() -> None:
    args = parse_args()
    config = build_run_config(args)
    output_dir = args.output_dir

    model, modules, monitor = train_with_monitoring(config=config, output_dir=output_dir)
    del model

    print("Training complete")
    print(f"  best correlation: {monitor.best_corr:.4f} at epoch {monitor.best_epoch}")
    print(f"  output dir: {output_dir}")
    print(f"  curves: {output_dir / 'training_curves.png'}")
    print(f"  history: {output_dir / 'training_history.csv'}")
    print(f"  model: {output_dir / 'best_model.pt'}")
    if modules:
        print(f"  modules: {output_dir / 'modules.tsv'}")
        print_top_modules(modules)
    else:
        print("  modules: none found with current thresholds")


if __name__ == "__main__":
    main()
