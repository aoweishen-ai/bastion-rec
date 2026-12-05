from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import gumbel_like


class MarginalUtilityRouter(nn.Module):
    def __init__(self, model_dim: int, num_configs: int, hidden_dim: int = 128,
                 num_stat_features: int = 4):
        super().__init__()
        self.num_configs = num_configs
        self.input_dim = 2 * model_dim + num_stat_features
        self.head = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_configs),
        )

    def features(self, last_state: torch.Tensor, mean_state: torch.Tensor,
                 statistics: torch.Tensor) -> torch.Tensor:
        return torch.cat([last_state, mean_state, statistics], dim=-1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)

    def scores(self, features: torch.Tensor, normalized_cost: torch.Tensor,
               price: float) -> torch.Tensor:
        return self.forward(features) - price * normalized_cost.unsqueeze(0)

    def select(self, features: torch.Tensor, normalized_cost: torch.Tensor,
               price: float) -> torch.Tensor:
        return torch.argmax(self.scores(features, normalized_cost, price), dim=-1)

    def relaxed_select(self, features: torch.Tensor, normalized_cost: torch.Tensor,
                       price: float, temperature: float) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.scores(features, normalized_cost, price)
        relaxed = torch.softmax((scores + gumbel_like(scores)) / temperature, dim=-1)
        hard = F.one_hot(torch.argmax(relaxed, dim=-1), self.num_configs).to(relaxed.dtype)
        straight_through = hard + relaxed - relaxed.detach()
        return straight_through, relaxed

    def allocation_log_prob(self, features: torch.Tensor, normalized_cost: torch.Tensor,
                            price: float, temperature: float,
                            actions: torch.Tensor) -> torch.Tensor:
        scores = self.scores(features, normalized_cost, price) / temperature
        return torch.log_softmax(scores, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    def allocation_distribution(self, features: torch.Tensor, normalized_cost: torch.Tensor,
                                price: float, temperature: float) -> torch.Tensor:
        return torch.softmax(self.scores(features, normalized_cost, price) / temperature, dim=-1)
