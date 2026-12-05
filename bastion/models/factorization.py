from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn


class MatrixFactorization(nn.Module):
    def __init__(self, num_users: int, num_items: int, dim: int):
        super().__init__()
        self.user = nn.Embedding(num_users, dim)
        self.item = nn.Embedding(num_items, dim)
        nn.init.normal_(self.user.weight, std=0.01)
        nn.init.normal_(self.item.weight, std=0.01)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        return (self.user(users) * self.item(items)).sum(-1)


def fit_matrix_factorization(histories: Sequence[Sequence[int]], num_items: int, dim: int,
                             steps: int, learning_rate: float, device: str,
                             generator: torch.Generator | None = None) -> torch.Tensor:
    pairs: List[tuple] = []
    for user, history in enumerate(histories):
        for item in history:
            pairs.append((user, item))
    model = MatrixFactorization(len(histories), num_items, dim).to(device)
    if not pairs:
        return model.item.weight.detach().cpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    users = torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device)
    items = torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device)
    batch = min(1024, len(pairs))
    for _ in range(steps):
        index = torch.randint(0, len(pairs), (batch,), device=device, generator=generator)
        positive_users = users[index]
        positive_items = items[index]
        negative_items = torch.randint(0, num_items, (batch,), device=device, generator=generator)
        positive = model(positive_users, positive_items)
        negative = model(positive_users, negative_items)
        loss = -torch.nn.functional.logsigmoid(positive - negative).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.item.weight.detach().cpu()
