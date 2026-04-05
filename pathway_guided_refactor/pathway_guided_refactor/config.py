from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class ExperimentConfig:
    """Hyperparameters and paths for pathway-guided training."""

    # Paths
    config_path: Path = Path("configs/default.yaml")
    pathway_dir: Path = Path("data/pathway_genes")
    pascalx_path: Path = Path("outputs/gene_pascalx_physchem_new.csv")
    output_dir: Path = Path("outputs/pathway_guided_refactor")

    # Model/training
    modalities: Optional[str] = None  # Comma-separated list, e.g. "sequence,structure"
    fusion_type: str = "transformer"  # transformer | mean
    hidden_dim: int = 128
    num_layers: int = 3
    dropout: float = 0.1
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 300
    lambda_contrast: float = 0.5
    lambda_pathway: float = 0.1
    temperature: float = 0.1
    max_pairs_per_pathway: int = 100
    checkpoint_every: int = 50
    log_interval: int = 10
    seed: int = 42
    device: str = "cuda"

    # Module discovery
    n_clusters: int = 200
    min_module_size: int = 5
    max_module_size: int = 100
    score_threshold: float = 3.0

    @classmethod
    def from_args(cls, args: Any) -> "ExperimentConfig":
        """Build config from argparse Namespace-like object."""
        kwargs: Dict[str, Any] = {}
        for field in fields(cls):
            if hasattr(args, field.name):
                kwargs[field.name] = getattr(args, field.name)
        return cls(**kwargs)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to plain dict with path values stringified."""
        raw = asdict(self)
        for k, v in raw.items():
            if isinstance(v, Path):
                raw[k] = str(v)
        return raw
