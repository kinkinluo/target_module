#!/usr/bin/env python3
from __future__ import annotations

"""
Run case-study module partitioning on gene subsets.

Inputs:
  - CSV files under pathway_guided_refactor/case_study/*.csv
    The first column is treated as the gene symbol list; other columns ignored.

Two modes per file:
  1) scratch: random init, end-to-end train on the induced subgraph
  2) pretrained: load full-network pretrained weights and run inference+clustering

This script does NOT change the core algorithm (model/loss/discovery); it only
changes the dataset (subgraph) and run mode (train vs load weights).
"""

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR


# Make `src` and the refactor package importable without installation.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
for _path in (PROJECT_ROOT, PACKAGE_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from src.data.dataset import load_protein_graph_dataset
from src.utils.config import load_config

from pathway_guided_refactor.data import PathwayDatabase, load_pascalx_scores
from pathway_guided_refactor.discovery import discover_modules_with_labels
from pathway_guided_refactor.losses import PathwayContrastiveLoss
from pathway_guided_refactor.model import PathwayGuidedGNN


@dataclass
class RunConfig:
    config_path: Path
    pathway_dir: Path
    pascalx_path: Path
    pretrained_weights: Path
    output_root: Path

    # training/discovery params
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    scratch_epochs: int = 300
    lambda_contrast: float = 0.5
    lambda_pathway: float = 0.1
    temperature: float = 0.1
    max_pairs_per_pathway: int = 100

    n_clusters: int = 200
    genes_per_cluster: int = 100
    min_clusters: int = 2
    min_module_size: int = 5
    max_module_size: int = 100
    score_threshold: float = 0.3

    device: str = "cuda"
    seed: int = 42
    log_interval: int = 10

    def to_json(self) -> Dict[str, object]:
        payload = asdict(self)
        for k, v in payload.items():
            if isinstance(v, Path):
                payload[k] = str(v)
        return payload


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_gene_list(csv_path: Path) -> List[str]:
    # Only first column matters.
    df = pd.read_csv(csv_path, usecols=[0], dtype=str, low_memory=False)
    genes = df.iloc[:, 0].astype(str).str.strip().str.upper()
    genes = genes[genes.notna() & (genes != "") & (genes != "NAN")]
    return genes.drop_duplicates().tolist()


def read_gene_table(path: Path) -> pd.DataFrame:
    """
    Read gene inputs.

    Expected formats:
      - .tsv: first column gene symbol, second column UniProt accession (has header)
      - .csv: first column gene symbol only (legacy)
    """
    if path.suffix.lower() == ".tsv":
        df = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
        if df.shape[1] < 2:
            raise ValueError(f"TSV must have at least 2 columns (gene, uniprot): {path}")
        gene = df.iloc[:, 0].astype(str).str.strip().str.upper()
        entry = df.iloc[:, 1].astype(str).str.strip().str.upper()
        out = pd.DataFrame({"gene": gene, "entry": entry})
    else:
        # Legacy CSV: only gene symbol column is used.
        gene_list = read_gene_list(path)
        out = pd.DataFrame({"gene": gene_list, "entry": [None] * len(gene_list)})

    out = out[out["gene"].notna() & (out["gene"] != "") & (out["gene"] != "NAN")].copy()
    # Dedup by gene symbol first to keep gene_list unique for pathway/pascalx alignment.
    out = out.drop_duplicates(subset=["gene"], keep="first").reset_index(drop=True)
    return out


def subset_dataset_from_table(full_dataset, gene_table: pd.DataFrame) -> Tuple[object, pd.DataFrame]:
    """
    Create induced subgraph dataset from gene table.

    Mapping priority:
      1) UniProt accession (entry) -> id_mapping.csv -> ENSP (node_id)
      2) fallback: gene symbol matches full_dataset.display_ids (upper)
    """
    node_id_to_idx = {nid: i for i, nid in enumerate(full_dataset.node_ids)}
    display_upper = np.array([g.upper() for g in full_dataset.display_ids], dtype=object)
    display_to_idx = {g: i for i, g in enumerate(display_upper)}

    # id_mapping.csv provides ENSP <-> UniProt; use it to resolve entry -> ENSP.
    idmap = pd.read_csv(PROJECT_ROOT / "id_mapping.csv", dtype=str)
    idmap["Entry"] = idmap["Entry"].astype(str).str.strip().str.upper()
    entry_to_node = dict(zip(idmap["Entry"], idmap["From"], strict=False))

    rows = []
    for _, row in gene_table.iterrows():
        gene = str(row["gene"]).strip().upper()
        entry = row.get("entry")
        entry = str(entry).strip().upper() if entry is not None and str(entry) != "nan" else None

        mapped_node_id = None
        mapped_idx = None
        method = None

        if entry:
            node_id = entry_to_node.get(entry)
            if node_id and node_id in node_id_to_idx:
                mapped_node_id = node_id
                mapped_idx = node_id_to_idx[node_id]
                method = "uniprot->enspid"

        if mapped_idx is None and gene in display_to_idx:
            mapped_idx = display_to_idx[gene]
            mapped_node_id = full_dataset.node_ids[mapped_idx]
            method = "display_id"

        rows.append(
            {
                "gene": gene,
                "entry": entry or "",
                "mapped": mapped_idx is not None,
                "method": method or "",
                "node_id": mapped_node_id or "",
                "node_idx": int(mapped_idx) if mapped_idx is not None else -1,
                "graph_display_id": full_dataset.display_ids[mapped_idx] if mapped_idx is not None else "",
            }
        )

    mapping_df = pd.DataFrame(rows)
    mapped_df = mapping_df[mapping_df["mapped"]].copy()
    # If multiple input genes map to the same node, keep the first and mark others.
    mapped_df["duplicate_node"] = mapped_df.duplicated(subset=["node_idx"], keep="first")
    dedup_df = mapped_df[~mapped_df["duplicate_node"]].copy()

    selected = dedup_df["node_idx"].to_numpy(dtype=np.int64)
    selected.sort()

    keep = np.zeros(len(full_dataset.node_ids), dtype=bool)
    keep[selected] = True

    full_edge = full_dataset.edge_index
    edge_mask = keep[full_edge[0]] & keep[full_edge[1]]

    remap = np.full(len(full_dataset.node_ids), -1, dtype=np.int64)
    remap[selected] = np.arange(len(selected), dtype=np.int64)
    sub_edge = remap[full_edge[:, edge_mask]]

    sub_modal = {k: v[selected] for k, v in full_dataset.modal_features.items()}
    sub_node_ids = [full_dataset.node_ids[i] for i in selected.tolist()]

    # Override display_ids with the input gene symbols (unique after dedup by gene + node).
    idx_to_gene = dict(zip(dedup_df["node_idx"].tolist(), dedup_df["gene"].tolist(), strict=False))
    sub_display_ids = [idx_to_gene[i] for i in selected.tolist()]

    sub = SimpleNamespace(
        node_ids=sub_node_ids,
        display_ids=sub_display_ids,
        modal_features=sub_modal,
        edge_index=sub_edge,
    )
    return sub, mapping_df


def save_cluster_labels(
    out_path: Path,
    dataset,
    labels: np.ndarray,
    pred_scores: np.ndarray,
    pascalx_scores: torch.Tensor,
) -> None:
    df = pd.DataFrame(
        {
            "node_idx": np.arange(len(labels), dtype=int),
            "node_id": dataset.node_ids,
            "display_id": dataset.display_ids,
            "cluster_id": labels.astype(int),
            "pred_importance": pred_scores,
            "pascalx_score": pascalx_scores.numpy(),
        }
    )
    df.to_csv(out_path, sep="\t", index=False)


def save_raw_clusters(out_path: Path, cluster_labels_tsv: Path) -> None:
    df = pd.read_csv(cluster_labels_tsv, sep="\t")
    groups = []
    for cluster_id, g in df.groupby("cluster_id"):
        genes = g["display_id"].astype(str).tolist()
        groups.append(
            {
                "cluster_id": int(cluster_id),
                "size": int(len(genes)),
                "mean_pascalx": float(np.mean(g["pascalx_score"].values)),
                "mean_pred_importance": float(np.mean(g["pred_importance"].values)),
                "genes": ",".join(genes),
            }
        )
    out_df = pd.DataFrame(groups).sort_values(["size", "mean_pascalx"], ascending=[False, False])
    out_df.to_csv(out_path, sep="\t", index=False)


def save_modules(out_path: Path, modules: Dict[int, Dict]) -> None:
    with open(out_path, "w") as f:
        f.write("module_id\tsize\tscore\ttop_pathway\tpathway_overlap\tgenes\n")
        for mid, info in sorted(modules.items(), key=lambda x: -x[1]["score"]):
            pathway_str = info["pathways"][0][0] if info["pathways"] else "none"
            overlap_str = f"{info['pathways'][0][1]:.2f}" if info["pathways"] else "0"
            genes_str = ",".join(info["genes"])
            f.write(
                f"{mid}\t{info['size']}\t{info['score']:.4f}\t"
                f"{pathway_str}\t{overlap_str}\t{genes_str}\n"
            )


def resolve_case_n_clusters(cfg: RunConfig, dataset) -> int:
    """
    Choose k from the effective case size so case modules do not get
    mechanically over-segmented by the previous fixed-k setting.
    """
    n_nodes = len(dataset.display_ids)
    if n_nodes < 2:
        return 1

    base_k = n_nodes // cfg.genes_per_cluster
    return min(n_nodes, max(cfg.min_clusters, base_k))


def train_scratch(
    cfg: RunConfig,
    dataset,
    output_dir: Path,
    n_clusters: int,
) -> Tuple[PathwayGuidedGNN, Dict[int, Dict]]:
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    pathway_db = PathwayDatabase(cfg.pathway_dir)
    pascalx_scores = load_pascalx_scores(cfg.pascalx_path, dataset.display_ids).to(device)

    input_dim = list(dataset.modal_features.values())[0].shape[1]
    model = PathwayGuidedGNN(
        input_dim=input_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_pathways=len(pathway_db.pathway_list),
        num_modalities=len(dataset.modal_features),
        dropout=cfg.dropout,
        fusion_type="transformer",
    ).to(device)

    optimizer = Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.scratch_epochs, eta_min=cfg.lr * 0.01)
    contrast_fn = PathwayContrastiveLoss(temperature=cfg.temperature)

    gene_list = dataset.display_ids
    positive_pairs = pathway_db.get_positive_pairs(
        gene_list, max_pairs_per_pathway=cfg.max_pairs_per_pathway, seed=cfg.seed
    )
    pathway_matrix = pathway_db.get_membership_matrix(gene_list).to(device)

    edge_index = torch.from_numpy(dataset.edge_index).long().to(device)
    modal_features = {k: torch.from_numpy(v).float().to(device) for k, v in dataset.modal_features.items()}

    history = []
    best_corr = -1.0
    best_epoch = 0
    best_state = None

    for epoch in range(cfg.scratch_epochs):
        model.train()
        optimizer.zero_grad()

        _, importance, pathway_logits, projection = model(modal_features, edge_index)

        mask = pascalx_scores > 0
        if mask.sum() > 0:
            loss_imp = F.mse_loss(importance[mask], pascalx_scores[mask])
        else:
            loss_imp = torch.tensor(0.0, device=device)

        loss_contrast = contrast_fn(projection, positive_pairs)

        pathway_mask = pathway_matrix.sum(dim=1) > 0
        if pathway_mask.sum() > 0:
            loss_pathway = F.binary_cross_entropy_with_logits(
                pathway_logits[pathway_mask], pathway_matrix[pathway_mask]
            )
        else:
            loss_pathway = torch.tensor(0.0, device=device)

        loss = loss_imp + cfg.lambda_contrast * loss_contrast + cfg.lambda_pathway * loss_pathway

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            if mask.sum() > 10:
                corr = torch.corrcoef(torch.stack([importance[mask], pascalx_scores[mask]]))[0, 1].item()
                if np.isnan(corr):
                    corr = 0.0
            else:
                corr = 0.0

        if corr >= best_corr:
            best_corr = corr
            best_epoch = epoch
            best_state = {k: v.clone().cpu() for k, v in model.state_dict().items()}

        if epoch % cfg.log_interval == 0 or epoch == cfg.scratch_epochs - 1:
            print(
                f"[scratch] epoch={epoch:4d} loss={loss.item():.4f} "
                f"imp={loss_imp.item():.4f} cont={loss_contrast.item():.4f} "
                f"path={loss_pathway.item():.4f} corr={corr:.4f} best={best_corr:.4f}"
            )

        history.append(
            {
                "epoch": epoch,
                "loss_total": loss.item(),
                "loss_importance": loss_imp.item(),
                "loss_contrast": loss_contrast.item(),
                "loss_pathway": loss_pathway.item(),
                "correlation": corr,
                "learning_rate": scheduler.get_last_lr()[0],
            }
        )

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    with open(output_dir / "train_summary.json", "w") as f:
        json.dump({"best_corr": best_corr, "best_epoch": best_epoch}, f, indent=2)

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        torch.save(model.state_dict(), output_dir / "best_model.pt")

    pascalx_scores_cpu = pascalx_scores.detach().cpu()
    modules, labels, pred_scores = discover_modules_with_labels(
        model=model,
        data=dataset,
        pascalx_scores=pascalx_scores_cpu,
        pathway_db=pathway_db,
        n_clusters=n_clusters,
        min_size=cfg.min_module_size,
        max_size=cfg.max_module_size,
        score_threshold=cfg.score_threshold,
        device=str(device),
    )

    save_cluster_labels(output_dir / "cluster_labels.tsv", dataset, labels, pred_scores, pascalx_scores_cpu)
    save_raw_clusters(output_dir / "clusters_raw.tsv", output_dir / "cluster_labels.tsv")
    save_modules(output_dir / "modules.tsv", modules)

    return model, modules


def infer_pretrained(
    cfg: RunConfig,
    dataset,
    output_dir: Path,
    n_clusters: int,
) -> Dict[int, Dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")

    pathway_db = PathwayDatabase(cfg.pathway_dir)
    pascalx_scores = load_pascalx_scores(cfg.pascalx_path, dataset.display_ids)

    input_dim = list(dataset.modal_features.values())[0].shape[1]
    model = PathwayGuidedGNN(
        input_dim=input_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_pathways=len(pathway_db.pathway_list),
        num_modalities=len(dataset.modal_features),
        dropout=cfg.dropout,
        fusion_type="transformer",
    ).to(device)

    state = torch.load(cfg.pretrained_weights, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    modules, labels, pred_scores = discover_modules_with_labels(
        model=model,
        data=dataset,
        pascalx_scores=pascalx_scores,
        pathway_db=pathway_db,
        n_clusters=n_clusters,
        min_size=cfg.min_module_size,
        max_size=cfg.max_module_size,
        score_threshold=cfg.score_threshold,
        device=str(device),
    )

    save_cluster_labels(output_dir / "cluster_labels.tsv", dataset, labels, pred_scores, pascalx_scores)
    save_raw_clusters(output_dir / "clusters_raw.tsv", output_dir / "cluster_labels.tsv")
    save_modules(output_dir / "modules.tsv", modules)

    return modules


def main():
    parser = argparse.ArgumentParser(description="Run pathway-guided case study on gene subsets")
    parser.add_argument("--config-path", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--pathway-dir", type=Path, default=Path("data/pathway_genes"))
    parser.add_argument("--pascalx-path", type=Path, default=Path("outputs/gene_pascalx_physchem_new.csv"))
    parser.add_argument("--pretrained-weights", type=Path, default=Path("outputs/pathway_guided/best_model.pt"))
    parser.add_argument("--case-dir", type=Path, default=Path("pathway_guided_refactor/case_study"))
    parser.add_argument("--output-root", type=Path, default=Path("pathway_guided_refactor/case_study/results"))
    parser.add_argument("--scratch-epochs", type=int, default=300)
    parser.add_argument("--genes-per-cluster", type=int, default=100)
    parser.add_argument("--min-clusters", type=int, default=2)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=10)
    args = parser.parse_args()

    cfg = RunConfig(
        config_path=args.config_path,
        pathway_dir=args.pathway_dir,
        pascalx_path=args.pascalx_path,
        pretrained_weights=args.pretrained_weights,
        output_root=args.output_root,
        scratch_epochs=args.scratch_epochs,
        genes_per_cluster=args.genes_per_cluster,
        min_clusters=args.min_clusters,
        device=args.device,
        seed=args.seed,
        log_interval=args.log_interval,
    )

    set_seed(cfg.seed)

    out_root = cfg.output_root
    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "run_config.json", "w") as f:
        json.dump(cfg.to_json(), f, indent=2)

    # Load full dataset once, then induce subgraphs per gene list.
    data_cfg = load_config(cfg.config_path)
    full_dataset = load_protein_graph_dataset(
        id_mapping_path=data_cfg["data"].get("id_mapping"),
        embedding_paths=data_cfg["data"].get("embeddings", {}),
        ppi_path=data_cfg["data"]["ppi_edges"],
        min_score=data_cfg["data"].get("min_score"),
        aligned_index_config=data_cfg["data"].get("aligned_index"),
    )
    print(f"[full] N={len(full_dataset.display_ids):,} E={full_dataset.edge_index.shape[1]:,}")

    # Prefer TSV inputs if present, otherwise fallback to legacy CSVs.
    tsv_files = sorted([p for p in args.case_dir.glob("*.tsv") if p.is_file()])
    csv_files = sorted([p for p in args.case_dir.glob("*.csv") if p.is_file()])
    input_files = tsv_files or csv_files
    if not input_files:
        raise SystemExit(f"No TSV/CSV files found under {args.case_dir}")

    for csv_path in input_files:
        stem = csv_path.stem
        print("\n" + "=" * 80)
        print(f"[case] {stem} ({csv_path})")
        print("=" * 80)

        gene_table = read_gene_table(csv_path)
        sub_dataset, mapping_df = subset_dataset_from_table(full_dataset, gene_table)

        genes_total = len(gene_table)
        found = int(mapping_df["mapped"].sum())
        missing = genes_total - found
        dup_nodes = int((mapping_df["mapped"] & mapping_df.duplicated(subset=["node_idx"], keep="first")).sum())

        print(
            f"[case] genes_total={genes_total:,} mapped={found:,} missing={missing:,} "
            f"duplicate_node_mappings={dup_nodes:,}"
        )
        print(f"[case] subgraph N={len(sub_dataset.display_ids):,} E={sub_dataset.edge_index.shape[1]:,}")

        case_n_clusters = resolve_case_n_clusters(cfg, sub_dataset)
        print(
            f"[case] resolved k={case_n_clusters:,} "
            f"(floor(subgraph_N / {cfg.genes_per_cluster}), min_clusters={cfg.min_clusters})"
        )

        case_out = out_root / stem
        case_out.mkdir(exist_ok=True)

        # Save lists for traceability.
        gene_table.to_csv(case_out / "input_genes.tsv", sep="\t", index=False)
        mapping_df.to_csv(case_out / "mapping.tsv", sep="\t", index=False)
        pd.DataFrame({"gene": mapping_df.loc[mapping_df["mapped"], "gene"].tolist()}).to_csv(
            case_out / "found_genes.tsv", sep="\t", index=False
        )
        pd.DataFrame({"gene": mapping_df.loc[~mapping_df["mapped"], "gene"].tolist()}).to_csv(
            case_out / "missing_genes.tsv", sep="\t", index=False
        )

        with open(case_out / "case_config.json", "w") as f:
            json.dump(
                {
                    "genes_total": genes_total,
                    "mapped_genes": found,
                    "missing_genes": missing,
                    "duplicate_node_mappings": dup_nodes,
                    "subgraph_nodes": len(sub_dataset.display_ids),
                    "subgraph_edges": int(sub_dataset.edge_index.shape[1]),
                    "genes_per_cluster": cfg.genes_per_cluster,
                    "min_clusters": cfg.min_clusters,
                    "resolved_n_clusters": case_n_clusters,
                },
                f,
                indent=2,
            )

        if len(sub_dataset.display_ids) < 2:
            print("[case] Not enough genes found in graph; skipping training/inference.")
            continue

        # (1) Pretrained inference
        pretrained_dir = case_out / "pretrained_infer"
        if (pretrained_dir / "modules.tsv").exists():
            print(f"[pretrained] Skipping (already exists): {pretrained_dir}")
        else:
            print(
                f"[pretrained] Running inference with k={case_n_clusters} "
                f"weights={cfg.pretrained_weights} -> {pretrained_dir}"
            )
            infer_pretrained(cfg, sub_dataset, pretrained_dir, n_clusters=case_n_clusters)

        # (2) Scratch end-to-end
        scratch_dir = case_out / "scratch_e2e"
        if cfg.scratch_epochs <= 0:
            print("[scratch] Skipping (scratch_epochs <= 0)")
        elif (scratch_dir / "modules.tsv").exists():
            print(f"[scratch] Skipping (already exists): {scratch_dir}")
        else:
            print(f"[scratch] Running end-to-end training from scratch with k={case_n_clusters} -> {scratch_dir}")
            train_scratch(cfg, sub_dataset, scratch_dir, n_clusters=case_n_clusters)

    print("\nDone.")


if __name__ == "__main__":
    main()
