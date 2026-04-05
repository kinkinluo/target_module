from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.fusion import MeanModalFusion, MultiModalFusion


class SimplifiedGNNLayer(nn.Module):
    """Memory-efficient mean-aggregation GNN layer."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.linear_self = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        src, dst = edge_index[0], edge_index[1]

        h = self.linear(x)
        h_self = self.linear_self(x)

        h_src = h[src]
        degree = torch.zeros(N, device=x.device)
        degree.scatter_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
        degree = degree.clamp(min=1)

        agg = torch.zeros(N, h.size(1), device=x.device)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand(-1, h.size(1)), h_src)
        agg = agg / degree.unsqueeze(-1)

        out = self.layer_norm(h_self + agg)
        out = F.relu(out)
        return self.dropout(out)


class PathwayGuidedGNN(nn.Module):
    """GNN with multi-modal fusion and multi-task heads."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_pathways: int,
        num_modalities: int,
        dropout: float = 0.1,
        fusion_type: str = "transformer",
    ):
        super().__init__()

        if fusion_type == "transformer":
            self.fusion = MultiModalFusion(
                input_dim=input_dim,
                num_modalities=num_modalities,
                hidden_dim=hidden_dim,
                num_heads=4,
                num_layers=1,
                dropout=dropout,
            )
        elif fusion_type == "mean":
            self.fusion = MeanModalFusion(
                input_dim=input_dim,
                num_modalities=num_modalities,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}. Expected 'transformer' or 'mean'.")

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
        # Keep insertion order to match training-time modality order (dict preserves order in Py3.7+).
        stacked = torch.stack(list(modal_features.values()), dim=1)
        fusion_output = self.fusion(stacked)
        x = fusion_output.fused

        for gnn in self.gnn_layers:
            x = gnn(x, edge_index) + x
            x = F.relu(x)

        x = self.layer_norm(x)
        importance = self.importance_head(x).squeeze(-1)
        pathway_logits = self.pathway_head(x)
        projection = self.projection(x)
        return x, importance, pathway_logits, projection
