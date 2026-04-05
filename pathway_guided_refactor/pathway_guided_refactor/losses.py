from __future__ import annotations

import random
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PathwayContrastiveLoss(nn.Module):
    """InfoNCE-style contrastive loss over pathway-positive pairs."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        embeddings: torch.Tensor,
        positive_pairs: List[Tuple[int, int]],
        num_negatives: int = 10,
        max_pairs: int = 1000,
    ) -> torch.Tensor:
        if not positive_pairs:
            return embeddings.new_tensor(0.0)

        batch_size = min(max_pairs, len(positive_pairs))
        sampled_pairs = random.sample(positive_pairs, batch_size)
        losses = []
        N = embeddings.size(0)

        for i, j in sampled_pairs:
            pos_sim = F.cosine_similarity(
                embeddings[i : i + 1], embeddings[j : j + 1], dim=1
            ) / self.temperature

            neg_idx = torch.randint(0, N, (num_negatives,), device=embeddings.device)
            neg_sim = F.cosine_similarity(
                embeddings[i : i + 1].expand(num_negatives, -1),
                embeddings[neg_idx],
                dim=1,
            ) / self.temperature

            logits = torch.cat([pos_sim, neg_sim])
            labels = torch.zeros(1, dtype=torch.long, device=embeddings.device)
            loss = F.cross_entropy(logits.unsqueeze(0), labels)
            losses.append(loss)

        return torch.stack(losses).mean()
