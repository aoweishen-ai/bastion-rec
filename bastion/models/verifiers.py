from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class HierarchicalProcessVerifier(nn.Module):
    def __init__(self, model_dim: int, latent_dim: int, num_levels: int, hidden_dim: int = 256):
        super().__init__()
        self.num_levels = num_levels
        self.prefix_projection = nn.Linear(latent_dim, model_dim, bias=False)
        self.trunks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(3 * model_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(num_levels)
        ])
        self.readouts = nn.ModuleList([nn.Linear(hidden_dim, 1, bias=False)
                                       for _ in range(num_levels)])

    def forward(self, level: int, request_state: torch.Tensor,
                codebook_sum: torch.Tensor) -> torch.Tensor:
        projected = self.prefix_projection(codebook_sum)
        features = torch.cat([request_state, projected, request_state * projected], dim=-1)
        return self.readouts[level](self.trunks[level](features)).squeeze(-1)


class TerminalListwiseVerifier(nn.Module):
    def __init__(self, model_dim: int, content_dim: int, num_items: int,
                 collaborative_dim: int = 64, hidden_dim: int = 512):
        super().__init__()
        self.content_projection = nn.Linear(content_dim, model_dim, bias=False)
        self.collaborative = nn.Embedding(num_items, collaborative_dim)
        self.collaborative_projection = nn.Linear(collaborative_dim, model_dim, bias=False)
        self.trunk = nn.Sequential(
            nn.Linear(4 * model_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, request_state: torch.Tensor, content: torch.Tensor,
                items: torch.Tensor) -> torch.Tensor:
        projected_content = self.content_projection(content)
        projected_collab = self.collaborative_projection(self.collaborative(items))
        features = torch.cat([
            request_state,
            projected_content,
            projected_collab,
            request_state * projected_content,
        ], dim=-1)
        return self.trunk(features).squeeze(-1)

    def initialize_collaborative(self, factors: torch.Tensor) -> None:
        with torch.no_grad():
            self.collaborative.weight.copy_(factors)


def codebook_prefix_sums(codebooks: List[torch.Tensor], identifiers: torch.Tensor,
                         level: int) -> torch.Tensor:
    total = None
    for index in range(level + 1):
        vectors = codebooks[index][identifiers[:, index]]
        total = vectors if total is None else total + vectors
    return total
