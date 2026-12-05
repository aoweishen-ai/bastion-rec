from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(dims: Sequence[int]) -> nn.Sequential:
    layers: List[nn.Module] = []
    for index in range(len(dims) - 1):
        layers.append(nn.Linear(dims[index], dims[index + 1]))
        if index < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ResidualQuantizedVAE(nn.Module):
    def __init__(self, content_dim: int, encoder_widths: Sequence[int], latent_dim: int,
                 num_levels: int, codebook_size: int, commitment_weight: float = 0.25):
        super().__init__()
        self.content_dim = content_dim
        self.latent_dim = latent_dim
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.commitment_weight = commitment_weight

        widths = list(encoder_widths)
        self.encoder = _mlp([content_dim] + widths + [latent_dim])
        self.decoder = _mlp([latent_dim] + widths[::-1] + [content_dim])
        self.codebooks = nn.ParameterList([
            nn.Parameter(torch.randn(codebook_size, latent_dim) * 0.01)
            for _ in range(num_levels)
        ])
        self._initialized = False

    def encode(self, content: torch.Tensor) -> torch.Tensor:
        return self.encoder(content)

    def quantize(self, latent: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        residual = latent
        codes = []
        residuals = []
        quantized = torch.zeros_like(latent)
        for level in range(self.num_levels):
            residuals.append(residual)
            table = self.codebooks[level]
            distances = torch.cdist(residual, table)
            index = torch.argmin(distances, dim=-1)
            selected = table[index]
            codes.append(index)
            quantized = quantized + selected
            residual = residual - selected
        return torch.stack(codes, dim=1), quantized, residuals

    def forward(self, content: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(content)
        codes, quantized, residuals = self.quantize(latent)
        straight_through = latent + (quantized - latent).detach()
        reconstruction = self.decoder(straight_through)
        loss = F.mse_loss(reconstruction, content, reduction="none").sum(-1).mean()
        for level in range(self.num_levels):
            selected = self.codebooks[level][codes[:, level]]
            residual = residuals[level]
            codebook_term = ((residual.detach() - selected) ** 2).sum(-1).mean()
            commitment_term = ((residual - selected.detach()) ** 2).sum(-1).mean()
            loss = loss + codebook_term + self.commitment_weight * commitment_term
        return loss, codes

    @torch.no_grad()
    def assign(self, content: torch.Tensor) -> torch.Tensor:
        latent = self.encode(content)
        codes, _, _ = self.quantize(latent)
        return codes

    @torch.no_grad()
    def initialize_codebooks(self, content: torch.Tensor, iters: int = 25) -> None:
        residual = self.encode(content)
        for level in range(self.num_levels):
            centroids = _kmeans(residual, self.codebook_size, iters)
            self.codebooks[level].copy_(centroids)
            distances = torch.cdist(residual, centroids)
            index = torch.argmin(distances, dim=-1)
            residual = residual - centroids[index]
        self._initialized = True


def _kmeans(points: torch.Tensor, clusters: int, iters: int) -> torch.Tensor:
    count = points.shape[0]
    if count == 0:
        return torch.randn(clusters, points.shape[1], device=points.device) * 0.01
    perm = torch.randperm(count).to(points.device)
    if count >= clusters:
        centroids = points[perm[:clusters]].clone()
    else:
        pad = points[torch.randint(0, count, (clusters - count,), device=points.device)]
        centroids = torch.cat([points.clone(), pad], dim=0)
    for _ in range(iters):
        distances = torch.cdist(points, centroids)
        assignment = torch.argmin(distances, dim=-1)
        sums = torch.zeros_like(centroids).index_add_(0, assignment, points)
        counts = torch.bincount(assignment, minlength=clusters).to(points.dtype)
        filled = counts > 0
        centroids[filled] = sums[filled] / counts[filled].unsqueeze(-1)
    return centroids


def codebook_usage(codes: np.ndarray, codebook_size: int) -> List[float]:
    usage = []
    for level in range(codes.shape[1]):
        unique = np.unique(codes[:, level])
        usage.append(float(len(unique)) / float(codebook_size))
    return usage
