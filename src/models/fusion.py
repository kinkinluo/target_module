"""多模态融合模块：利用轻量 Transformer 编码器实现模态自注意力."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import nn


@dataclass
class FusionOutput:
    fused: torch.Tensor
    modal_tokens: torch.Tensor


class MultiModalFusion(nn.Module):
    """将多个模态的节点特征编码为单一融合表示."""

    def __init__(
        self,
        input_dim: int,
        num_modalities: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 1,
        dropout: float = 0.1,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.num_modalities = num_modalities
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation=activation,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers)
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.modal_positional = nn.Parameter(torch.randn(1, num_modalities, hidden_dim))
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        modal_features: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> FusionOutput:
        """modal_features: [batch, num_modalities, input_dim]."""
        if modal_features.dim() != 3:
            raise ValueError("modal_features must be 3D tensor [batch, num_modalities, input_dim]")
        if modal_features.size(1) != self.num_modalities:
            raise ValueError(
                f"Expected {self.num_modalities} modalities, got {modal_features.size(1)}"
            )

        batch_size = modal_features.size(0)
        x = self.input_proj(modal_features)
        x = x + self.modal_positional[:, : self.num_modalities]

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        if key_padding_mask is not None:
            if key_padding_mask.size() != (batch_size, self.num_modalities):
                raise ValueError("key_padding_mask must be [batch, num_modalities]")
            key_padding_mask = torch.cat(
                [torch.zeros(batch_size, 1, device=key_padding_mask.device, dtype=key_padding_mask.dtype), key_padding_mask],
                dim=1,
            )

        encoded = self.encoder(x, src_key_padding_mask=key_padding_mask)
        cls_embedding = self.layer_norm(encoded[:, 0])
        cls_embedding = self.dropout(cls_embedding)

        modal_tokens = self.layer_norm(encoded[:, 1:])
        return FusionOutput(fused=cls_embedding, modal_tokens=modal_tokens)


class MeanModalFusion(nn.Module):
    """无需自注意力的多模态融合：线性投影后对模态维做 mean pooling."""

    def __init__(
        self,
        input_dim: int,
        num_modalities: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_modalities = num_modalities
        self.hidden_dim = hidden_dim

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        modal_features: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> FusionOutput:
        """modal_features: [batch, num_modalities, input_dim]."""
        if modal_features.dim() != 3:
            raise ValueError("modal_features must be 3D tensor [batch, num_modalities, input_dim]")
        if modal_features.size(1) != self.num_modalities:
            raise ValueError(
                f"Expected {self.num_modalities} modalities, got {modal_features.size(1)}"
            )

        x = self.input_proj(modal_features)
        modal_tokens = self.layer_norm(x)

        if key_padding_mask is not None:
            batch_size = modal_features.size(0)
            if key_padding_mask.size() != (batch_size, self.num_modalities):
                raise ValueError("key_padding_mask must be [batch, num_modalities]")
            valid = (~key_padding_mask).to(modal_tokens.dtype).unsqueeze(-1)
            summed = (modal_tokens * valid).sum(dim=1)
            denom = valid.sum(dim=1).clamp(min=1.0)
            fused = summed / denom
        else:
            fused = modal_tokens.mean(dim=1)

        fused = self.dropout(fused)
        return FusionOutput(fused=fused, modal_tokens=modal_tokens)
