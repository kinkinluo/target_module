#!/usr/bin/env python3
from __future__ import annotations

"""
Search case-specific k values on pretrained embeddings, then optionally run the
final pretrained/scratch partitioning with the selected k.

Selection rule:
  1) derive candidate k values from ceil(N / target_size)
  2) evaluate each candidate on pretrained embeddings
  3) keep candidates with enough kept modules when possible
  4) retain candidates close to the best overlap and score
  5) choose the candidate whose kept-module median size is closest to the
     full-network module median
"""

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans


CASE_STUDY_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CASE_STUDY_DIR.parents[1]
PACKAGE_ROOT = PROJECT_ROOT / "pathway_guided_refactor"
for _path in (CASE_STUDY_DIR, PROJECT_ROOT, PACKAGE_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from run_case_study import (  # noqa: E402
    RunConfig,
    infer_pretrained,
    read_gene_table,
    set_seed,
    subset_dataset_from_table,
    train_scratch,
)
from src.data.dataset import load_protein_graph_dataset  # noqa: E402
from src.utils.config import load_config  # noqa: E402

from pathway_guided_refactor.data import PathwayDatabase, load_pascalx_scores  # noqa: E402
from pathway_guided_refactor.discovery import annotate_module_pathways  # noqa: E402
from pathway_guided_refactor.model import PathwayGuidedGNN  # noqa: E402


@dataclass
class SearchConfig:
    case_dir: Path
    output_root: Path
    full_modules_path: Path
    target_sizes: List[int]
    case_names: List[str]
    min_kept_modules: int = 5
    metric_fraction: float = 0.9
    relaxed_metric_fraction: float = 0.8
    search_only: bool = False
    overwrite: bool = False

    def to_json(self) -> Dict[str, object]:
        payload = asdict(self)
        for key, value in payload.items():
            if isinstance(value, Path):
                payload[key] = str(value)
        return payload


def parse_int_list(raw: str) -> List[int]:
    values = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        value = int(chunk)
        if value <= 0:
            raise ValueError(f"Expected positive integers, got {value}")
        values.append(value)
    if not values:
        raise ValueError("No positive integers were provided")
    return sorted(set(values))


def parse_str_list(raw: str) -> List[str]:
    return [chunk.strip() for chunk in raw.split(",") if chunk.strip()]


def discover_case_paths(case_dir: Path, case_names: Sequence[str]) -> List[Path]:
    if case_names:
        paths = []
        for name in case_names:
            tsv_path = case_dir / f"{name}.tsv"
            csv_path = case_dir / f"{name}.csv"
            if tsv_path.exists():
                paths.append(tsv_path)
            elif csv_path.exists():
                paths.append(csv_path)
            else:
                raise FileNotFoundError(f"Case '{name}' not found under {case_dir}")
        return paths

    by_stem: Dict[str, Path] = {}
    for path in sorted(case_dir.glob("*.csv")):
        by_stem[path.stem] = path
    for path in sorted(case_dir.glob("*.tsv")):
        by_stem[path.stem] = path
    return [by_stem[stem] for stem in sorted(by_stem)]


def read_full_network_median(modules_path: Path) -> float:
    sizes = []
    with open(modules_path, "r", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            sizes.append(int(row["size"]))
    if not sizes:
        raise ValueError(f"No module sizes found in {modules_path}")
    return float(np.median(np.asarray(sizes, dtype=float)))


def build_pretrained_model(
    cfg: RunConfig,
    dataset,
    pathway_db: PathwayDatabase,
    device: torch.device,
) -> PathwayGuidedGNN:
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
    state = torch.load(cfg.pretrained_weights, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def compute_embeddings(model: PathwayGuidedGNN, dataset, device: torch.device) -> np.ndarray:
    edge_index = torch.tensor(dataset.edge_index, dtype=torch.long, device=device)
    modal_features = {
        key: torch.tensor(value, dtype=torch.float32, device=device)
        for key, value in dataset.modal_features.items()
    }
    with torch.no_grad():
        embeddings, _, _, _ = model(modal_features, edge_index)
    return embeddings.detach().cpu().numpy()


def filter_modules(
    labels: np.ndarray,
    dataset,
    pascalx_scores: np.ndarray,
    pathway_db: PathwayDatabase,
    cfg: RunConfig,
) -> Dict[int, Dict[str, object]]:
    clusters: Dict[int, List[int]] = {}
    for idx, label in enumerate(labels):
        clusters.setdefault(int(label), []).append(idx)

    filtered: Dict[int, Dict[str, object]] = {}
    for module_id, nodes in clusters.items():
        size = len(nodes)
        if size < cfg.min_module_size or size > cfg.max_module_size:
            continue

        module_score = float(np.mean([float(pascalx_scores[node]) for node in nodes]))
        if module_score < cfg.score_threshold:
            continue

        genes = [dataset.display_ids[node] for node in nodes]
        filtered[module_id] = {
            "nodes": nodes,
            "genes": genes,
            "size": size,
            "score": module_score,
        }

    for module_id, module in filtered.items():
        module["pathways"] = annotate_module_pathways(module["genes"], pathway_db)

    return filtered


def evaluate_candidate(
    embeddings: np.ndarray,
    dataset,
    pascalx_scores: np.ndarray,
    pathway_db: PathwayDatabase,
    cfg: RunConfig,
    k: int,
    full_median_size: float,
) -> Dict[str, object]:
    kmeans = KMeans(n_clusters=k, random_state=cfg.seed, n_init=10)
    labels = kmeans.fit_predict(embeddings)
    modules = filter_modules(labels, dataset, pascalx_scores, pathway_db, cfg)

    if not modules:
        return {
            "k": k,
            "n_modules": 0,
            "keep_ratio": 0.0,
            "median_size": 0.0,
            "mean_size": 0.0,
            "mean_score": 0.0,
            "mean_overlap": 0.0,
            "size_distance": float("inf"),
        }

    sizes = np.asarray([module["size"] for module in modules.values()], dtype=float)
    scores = np.asarray([module["score"] for module in modules.values()], dtype=float)
    overlaps = np.asarray(
        [
            float(module["pathways"][0][1]) if module["pathways"] else 0.0
            for module in modules.values()
        ],
        dtype=float,
    )
    median_size = float(np.median(sizes))
    return {
        "k": k,
        "n_modules": int(len(modules)),
        "keep_ratio": float(len(modules) / k),
        "median_size": median_size,
        "mean_size": float(np.mean(sizes)),
        "mean_score": float(np.mean(scores)),
        "mean_overlap": float(np.mean(overlaps)),
        "size_distance": float(abs(median_size - full_median_size)),
    }


def choose_best(candidates: List[Dict[str, object]], cfg: SearchConfig) -> Dict[str, object]:
    valid = [row for row in candidates if int(row["n_modules"]) >= cfg.min_kept_modules]
    pool = valid if valid else candidates

    max_overlap = max(float(row["mean_overlap"]) for row in pool)
    max_score = max(float(row["mean_score"]) for row in pool)

    strict = [
        row
        for row in pool
        if float(row["mean_overlap"]) >= cfg.metric_fraction * max_overlap
        and float(row["mean_score"]) >= cfg.metric_fraction * max_score
    ]
    if strict:
        filtered = strict
        stage = f"strict_{cfg.metric_fraction:.2f}"
    else:
        relaxed = [
            row
            for row in pool
            if float(row["mean_overlap"]) >= cfg.relaxed_metric_fraction * max_overlap
            and float(row["mean_score"]) >= cfg.relaxed_metric_fraction * max_score
        ]
        if relaxed:
            filtered = relaxed
            stage = f"relaxed_{cfg.relaxed_metric_fraction:.2f}"
        else:
            filtered = pool
            stage = "fallback"

    best = min(
        filtered,
        key=lambda row: (
            float(row["size_distance"]),
            -float(row["keep_ratio"]),
            -float(row["mean_overlap"]),
            -float(row["mean_score"]),
        ),
    )
    selected = dict(best)
    selected["selection_stage"] = stage
    return selected


def count_duplicate_node_mappings(mapping_df: pd.DataFrame) -> int:
    return int((mapping_df["mapped"] & mapping_df.duplicated(subset=["node_idx"], keep="first")).sum())


def read_module_summary(modules_path: Path) -> Dict[str, object]:
    if not modules_path.exists():
        return {"n_modules": 0, "median_size": None}

    sizes = []
    with open(modules_path, "r", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            sizes.append(int(row["size"]))
    if not sizes:
        return {"n_modules": 0, "median_size": None}
    return {
        "n_modules": len(sizes),
        "median_size": float(np.median(np.asarray(sizes, dtype=float))),
    }


def read_best_corr(summary_path: Path) -> float | None:
    if not summary_path.exists():
        return None
    with open(summary_path, "r") as handle:
        payload = json.load(handle)
    return payload.get("best_corr")


def run_case(
    case_path: Path,
    full_dataset,
    pathway_db: PathwayDatabase,
    cfg: RunConfig,
    search_cfg: SearchConfig,
    full_median_size: float,
) -> tuple[list[Dict[str, object]], Dict[str, object] | None]:
    stem = case_path.stem
    print("\n" + "=" * 80)
    print(f"[search-case] {stem} ({case_path})")
    print("=" * 80)

    try:
        gene_table = read_gene_table(case_path)
    except Exception as exc:
        print(f"[search-case] Skipping invalid input: {exc}")
        return [], None

    sub_dataset, mapping_df = subset_dataset_from_table(full_dataset, gene_table)
    genes_total = len(gene_table)
    mapped = int(mapping_df["mapped"].sum())
    missing = genes_total - mapped
    duplicate_nodes = count_duplicate_node_mappings(mapping_df)

    print(
        f"[search-case] genes_total={genes_total:,} mapped={mapped:,} missing={missing:,} "
        f"duplicate_node_mappings={duplicate_nodes:,}"
    )
    print(f"[search-case] subgraph N={len(sub_dataset.display_ids):,} E={sub_dataset.edge_index.shape[1]:,}")

    case_out = search_cfg.output_root / stem
    case_out.mkdir(parents=True, exist_ok=True)
    gene_table.to_csv(case_out / "input_genes.tsv", sep="\t", index=False)
    mapping_df.to_csv(case_out / "mapping.tsv", sep="\t", index=False)
    pd.DataFrame({"gene": mapping_df.loc[mapping_df["mapped"], "gene"].tolist()}).to_csv(
        case_out / "found_genes.tsv",
        sep="\t",
        index=False,
    )
    pd.DataFrame({"gene": mapping_df.loc[~mapping_df["mapped"], "gene"].tolist()}).to_csv(
        case_out / "missing_genes.tsv",
        sep="\t",
        index=False,
    )

    if len(sub_dataset.display_ids) < 2:
        case_payload = {
            "case": stem,
            "selected_k": None,
            "genes_total": genes_total,
            "mapped_genes": mapped,
            "missing_genes": missing,
            "duplicate_node_mappings": duplicate_nodes,
            "subgraph_nodes": len(sub_dataset.display_ids),
            "subgraph_edges": int(sub_dataset.edge_index.shape[1]),
            "selection_stage": "not_enough_nodes",
        }
        with open(case_out / "case_config.json", "w") as handle:
            json.dump(case_payload, handle, indent=2)
        print("[search-case] Not enough nodes after mapping; skipping.")
        return [], case_payload

    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    model = build_pretrained_model(cfg, sub_dataset, pathway_db, device)
    embeddings = compute_embeddings(model, sub_dataset, device)
    pascalx_scores = load_pascalx_scores(cfg.pascalx_path, sub_dataset.display_ids).numpy()

    candidate_ks = sorted(
        {
            max(2, math.ceil(len(sub_dataset.display_ids) / target_size))
            for target_size in search_cfg.target_sizes
        }
    )
    print(f"[search-case] candidate k values = {candidate_ks}")

    candidate_rows: List[Dict[str, object]] = []
    for k in candidate_ks:
        row = evaluate_candidate(
            embeddings=embeddings,
            dataset=sub_dataset,
            pascalx_scores=pascalx_scores,
            pathway_db=pathway_db,
            cfg=cfg,
            k=k,
            full_median_size=full_median_size,
        )
        row["case"] = stem
        candidate_rows.append(row)
        print(
            f"  k={int(row['k']):>3} modules={int(row['n_modules']):>2} "
            f"keep={float(row['keep_ratio']):.2f} median={float(row['median_size']):.1f} "
            f"mean_score={float(row['mean_score']):.3f} mean_overlap={float(row['mean_overlap']):.3f}"
        )

    selected = choose_best(candidate_rows, search_cfg)
    print(
        f"[search-case] selected k={selected['k']} median={selected['median_size']:.1f} "
        f"modules={selected['n_modules']} keep={selected['keep_ratio']:.2f} "
        f"stage={selected['selection_stage']}"
    )

    with open(case_out / "k_search_results.tsv", "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case",
                "k",
                "n_modules",
                "keep_ratio",
                "median_size",
                "mean_size",
                "mean_score",
                "mean_overlap",
                "size_distance",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(candidate_rows)

    case_payload = {
        "case": stem,
        "genes_total": genes_total,
        "mapped_genes": mapped,
        "missing_genes": missing,
        "duplicate_node_mappings": duplicate_nodes,
        "subgraph_nodes": len(sub_dataset.display_ids),
        "subgraph_edges": int(sub_dataset.edge_index.shape[1]),
        "target_sizes": search_cfg.target_sizes,
        "selected_k": int(selected["k"]),
        "selected_metrics": {
            "n_modules": int(selected["n_modules"]),
            "keep_ratio": float(selected["keep_ratio"]),
            "median_size": float(selected["median_size"]),
            "mean_size": float(selected["mean_size"]),
            "mean_score": float(selected["mean_score"]),
            "mean_overlap": float(selected["mean_overlap"]),
            "size_distance": float(selected["size_distance"]),
        },
        "selection_stage": selected["selection_stage"],
        "metric_fraction": search_cfg.metric_fraction,
        "relaxed_metric_fraction": search_cfg.relaxed_metric_fraction,
        "min_kept_modules": search_cfg.min_kept_modules,
        "full_network_median_module_size": full_median_size,
        "selection_rule": (
            "search on pretrained embeddings; prefer candidates with enough kept modules, "
            "retain those close to best overlap and score, then pick the candidate whose "
            "kept-module median size is closest to the full-network median"
        ),
    }
    with open(case_out / "case_config.json", "w") as handle:
        json.dump(case_payload, handle, indent=2)

    if not search_cfg.search_only:
        pretrained_dir = case_out / "pretrained_infer"
        if search_cfg.overwrite or not (pretrained_dir / "modules.tsv").exists():
            print(f"[final-pretrained] running with selected k={selected['k']} -> {pretrained_dir}")
            infer_pretrained(cfg, sub_dataset, pretrained_dir, n_clusters=int(selected["k"]))
        else:
            print(f"[final-pretrained] skipping existing output: {pretrained_dir}")

        scratch_dir = case_out / "scratch_e2e"
        if cfg.scratch_epochs <= 0:
            print("[final-scratch] skipping because scratch_epochs <= 0")
        elif search_cfg.overwrite or not (scratch_dir / "modules.tsv").exists():
            print(f"[final-scratch] running with selected k={selected['k']} -> {scratch_dir}")
            train_scratch(cfg, sub_dataset, scratch_dir, n_clusters=int(selected["k"]))
        else:
            print(f"[final-scratch] skipping existing output: {scratch_dir}")

        pretrained_summary = read_module_summary(pretrained_dir / "modules.tsv")
        scratch_summary = read_module_summary(scratch_dir / "modules.tsv")
        case_payload["final_outputs"] = {
            "pretrained": pretrained_summary,
            "scratch": scratch_summary,
            "scratch_best_corr": read_best_corr(scratch_dir / "train_summary.json"),
        }
        with open(case_out / "case_config.json", "w") as handle:
            json.dump(case_payload, handle, indent=2)

    return candidate_rows, case_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Search case-specific k values and optionally run final partitioning")
    parser.add_argument("--config-path", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--pathway-dir", type=Path, default=Path("data/pathway_genes"))
    parser.add_argument("--pascalx-path", type=Path, default=Path("outputs/gene_pascalx_physchem_new.csv"))
    parser.add_argument("--pretrained-weights", type=Path, default=Path("outputs/pathway_guided/best_model.pt"))
    parser.add_argument("--full-modules-path", type=Path, default=Path("outputs/pathway_guided/modules.tsv"))
    parser.add_argument("--case-dir", type=Path, default=Path("pathway_guided_refactor/case_study"))
    parser.add_argument(
        "--case-names",
        type=str,
        default="",
        help="Comma-separated case stems to run, for example: 446_504,446_OCE,MS,OCE",
    )
    parser.add_argument(
        "--target-sizes",
        type=str,
        default="50,60,70,80,90,100",
        help="Comma-separated target module sizes used to derive candidate k values",
    )
    parser.add_argument("--output-root", type=Path, default=Path("pathway_guided_refactor/case_study/results_k_search"))
    parser.add_argument("--min-kept-modules", type=int, default=5)
    parser.add_argument("--metric-fraction", type=float, default=0.9)
    parser.add_argument("--relaxed-metric-fraction", type=float, default=0.8)
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--scratch-epochs", type=int, default=300)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=10)
    args = parser.parse_args()

    target_sizes = parse_int_list(args.target_sizes)
    case_names = parse_str_list(args.case_names)

    cfg = RunConfig(
        config_path=args.config_path,
        pathway_dir=args.pathway_dir,
        pascalx_path=args.pascalx_path,
        pretrained_weights=args.pretrained_weights,
        output_root=args.output_root,
        scratch_epochs=args.scratch_epochs,
        device=args.device,
        seed=args.seed,
        log_interval=args.log_interval,
    )
    search_cfg = SearchConfig(
        case_dir=args.case_dir,
        output_root=args.output_root,
        full_modules_path=args.full_modules_path,
        target_sizes=target_sizes,
        case_names=case_names,
        min_kept_modules=args.min_kept_modules,
        metric_fraction=args.metric_fraction,
        relaxed_metric_fraction=args.relaxed_metric_fraction,
        search_only=args.search_only,
        overwrite=args.overwrite,
    )

    set_seed(cfg.seed)

    output_root = search_cfg.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    with open(output_root / "run_config.json", "w") as handle:
        json.dump(
            {
                "base_run_config": cfg.to_json(),
                "search_config": search_cfg.to_json(),
            },
            handle,
            indent=2,
        )

    full_median_size = read_full_network_median(search_cfg.full_modules_path)
    print(f"[search] full-network median module size = {full_median_size:.1f}")

    data_cfg = load_config(cfg.config_path)
    full_dataset = load_protein_graph_dataset(
        id_mapping_path=data_cfg["data"].get("id_mapping"),
        embedding_paths=data_cfg["data"].get("embeddings", {}),
        ppi_path=data_cfg["data"]["ppi_edges"],
        min_score=data_cfg["data"].get("min_score"),
        aligned_index_config=data_cfg["data"].get("aligned_index"),
    )
    print(f"[full] N={len(full_dataset.display_ids):,} E={full_dataset.edge_index.shape[1]:,}")

    case_paths = discover_case_paths(search_cfg.case_dir, search_cfg.case_names)
    if not case_paths:
        raise SystemExit(f"No case files found under {search_cfg.case_dir}")

    pathway_db = PathwayDatabase(cfg.pathway_dir)

    all_candidate_rows: List[Dict[str, object]] = []
    selected_rows: List[Dict[str, object]] = []
    skipped_cases: List[str] = []

    for case_path in case_paths:
        candidate_rows, case_payload = run_case(
            case_path=case_path,
            full_dataset=full_dataset,
            pathway_db=pathway_db,
            cfg=cfg,
            search_cfg=search_cfg,
            full_median_size=full_median_size,
        )
        all_candidate_rows.extend(candidate_rows)
        if case_payload is None:
            skipped_cases.append(case_path.stem)
            continue
        selected_rows.append(case_payload)

    with open(output_root / "k_search_summary.tsv", "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case",
                "k",
                "n_modules",
                "keep_ratio",
                "median_size",
                "mean_size",
                "mean_score",
                "mean_overlap",
                "size_distance",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(all_candidate_rows)

    with open(output_root / "selected_k_summary.json", "w") as handle:
        json.dump(selected_rows, handle, indent=2)

    selected_summary_rows = []
    for row in selected_rows:
        selected_summary_rows.append(
            {
                "case": row["case"],
                "selected_k": row.get("selected_k"),
                "selection_stage": row.get("selection_stage"),
                "subgraph_nodes": row.get("subgraph_nodes"),
                "selected_n_modules": row.get("selected_metrics", {}).get("n_modules"),
                "selected_median_size": row.get("selected_metrics", {}).get("median_size"),
                "pretrained_n_modules": row.get("final_outputs", {}).get("pretrained", {}).get("n_modules"),
                "pretrained_median_size": row.get("final_outputs", {}).get("pretrained", {}).get("median_size"),
                "scratch_n_modules": row.get("final_outputs", {}).get("scratch", {}).get("n_modules"),
                "scratch_median_size": row.get("final_outputs", {}).get("scratch", {}).get("median_size"),
                "scratch_best_corr": row.get("final_outputs", {}).get("scratch_best_corr"),
            }
        )

    with open(output_root / "selected_k_summary.tsv", "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case",
                "selected_k",
                "selection_stage",
                "subgraph_nodes",
                "selected_n_modules",
                "selected_median_size",
                "pretrained_n_modules",
                "pretrained_median_size",
                "scratch_n_modules",
                "scratch_median_size",
                "scratch_best_corr",
            ],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(selected_summary_rows)

    if skipped_cases:
        print(f"\n[done] completed with skipped invalid cases: {', '.join(skipped_cases)}")
    else:
        print("\n[done] completed without skipped cases")
    print(output_root)


if __name__ == "__main__":
    main()
