from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from ..config import TokenizerConfig
from ..tokenizer.rqvae import ResidualQuantizedVAE, codebook_usage
from ..tokenizer.semantic_ids import (SemanticIdSpace, build_identifiers,
                                      required_disambiguation_size)


def train_tokenizer(content: np.ndarray, config: TokenizerConfig, device: str,
                    log_every: int = 0, seed: int = 0
                    ) -> Tuple[ResidualQuantizedVAE, np.ndarray, SemanticIdSpace]:
    tensor = torch.tensor(content, dtype=torch.float32, device=device)
    sampler = torch.Generator(device="cpu")
    sampler.manual_seed(seed)
    model = ResidualQuantizedVAE(
        content_dim=config.content_dim,
        encoder_widths=config.encoder_widths,
        latent_dim=config.latent_dim,
        num_levels=config.semantic_levels,
        codebook_size=config.codebook_size,
        commitment_weight=config.commitment_weight,
    ).to(device)

    init_size = min(max(config.kmeans_init_size, 1), tensor.shape[0])
    init_index = torch.randperm(tensor.shape[0], generator=sampler)[:init_size].to(device)
    model.initialize_codebooks(tensor[init_index], iters=config.kmeans_iters)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    size = tensor.shape[0]
    for step in range(config.steps):
        index = torch.randint(0, size, (min(config.batch_size, size),),
                              generator=sampler).to(device)
        loss, _ = model(tensor[index])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if log_every and step % log_every == 0:
            print(f"[tokenizer] step {step} loss {float(loss.item()):.4f}")

    model.eval()
    with torch.no_grad():
        semantic = model.assign(tensor).cpu().numpy()
    disambiguation = required_disambiguation_size(semantic, config.disambiguation_size,
                                                  config.grow_disambiguation)
    identifiers = build_identifiers(semantic, disambiguation)
    space = SemanticIdSpace(config.semantic_levels, config.codebook_size, disambiguation)
    usage = codebook_usage(semantic, config.codebook_size)
    model.usage = usage
    if log_every:
        print(f"[tokenizer] codebook usage {['%.3f' % value for value in usage]}")
    return model, identifiers, space
