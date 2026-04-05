from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    package_root = Path(__file__).resolve().parents[1]
    project_root = package_root.parent
    for path in (project_root, package_root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from pathway_guided_refactor.config import ExperimentConfig
    from pathway_guided_refactor.trainer import PathwayTrainer
else:
    from .config import ExperimentConfig
    from .trainer import PathwayTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refactored pathway-guided training pipeline")
    parser.add_argument("--config-path", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--pathway-dir", type=Path, default=Path("data/pathway_genes"))
    parser.add_argument("--pascalx-path", type=Path, default=Path("outputs/gene_pascalx_physchem_new.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pathway_guided_refactor"))

    parser.add_argument(
        "--modalities",
        type=str,
        default=None,
        help="Comma-separated subset of modalities to use (e.g. 'sequence,structure'). Default: use all in YAML.",
    )
    parser.add_argument(
        "--fusion-type",
        type=str,
        default="transformer",
        choices=("transformer", "mean"),
        help="Fusion module for multi-modal inputs.",
    )
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lambda-contrast", type=float, default=0.5)
    parser.add_argument("--lambda-pathway", type=float, default=0.1)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--max-pairs-per-pathway", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--n-clusters", type=int, default=200)
    parser.add_argument("--min-module-size", type=int, default=5)
    parser.add_argument("--max-module-size", type=int, default=100)
    parser.add_argument("--score-threshold", type=float, default=3.0)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    cfg = ExperimentConfig.from_args(args)
    trainer = PathwayTrainer(cfg)
    model, modules, monitor = trainer.train()

    print("\n" + "=" * 80)
    print("Summary")
    print("=" * 80)
    print(f"  Best correlation: {monitor.best_corr:.4f}")
    print(f"  Modules discovered: {len(modules)}")
    print(f"  Output directory: {cfg.output_dir}")
    if modules:
        print(f"  Modules file: {Path(cfg.output_dir) / 'modules.tsv'}")
        print(f"  Best model: {Path(cfg.output_dir) / 'best_model.pt'}")


if __name__ == "__main__":
    main()
