"""SASRec (Kang and McAuley, 2018), a discriminative reference for the benchmark.

This is a compact re-implementation: causal self-attention over the item history with learned
positional embeddings, trained with full softmax cross-entropy over the catalogue at every
position, and model selection by validation NDCG@10. Scores are computed over the full
catalogue at test time, as for every other system.
"""
from __future__ import annotations

import copy
import random
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..bench.protocol import Recommendation, Request
from ..data.dataset import SequentialDataset
from ..evaluation.metrics import ndcg_at_k


class SASRec(nn.Module):
    def __init__(self, num_items: int, max_length: int, dim: int = 64, heads: int = 2,
                 layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.num_items = num_items
        self.max_length = max_length
        self.item = nn.Embedding(num_items + 1, dim, padding_idx=0)   # index 0 is padding
        self.position = nn.Embedding(max_length, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.item.weight, std=0.02)
        nn.init.normal_(self.position.weight, std=0.02)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        length = sequence.shape[1]
        positions = torch.arange(length, device=sequence.device).unsqueeze(0)
        hidden = self.dropout(self.item(sequence) + self.position(positions))
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool,
                                       device=sequence.device), diagonal=1)
        padding = sequence == 0
        # Block future positions and padded keys; every position may always attend to itself,
        # so left-padded rows never have an empty attention set.
        blocked = causal.unsqueeze(0) | padding.unsqueeze(1)
        blocked = blocked & ~torch.eye(length, dtype=torch.bool, device=sequence.device)
        heads = self.blocks.layers[0].self_attn.num_heads
        mask = blocked.repeat_interleave(heads, dim=0)
        hidden = hidden * (~padding).unsqueeze(-1)
        hidden = self.blocks(hidden, mask=mask)
        return self.norm(hidden)

    def scores(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden @ self.item.weight[1:].T


def _left_pad(rows: Sequence[Sequence[int]], length: int) -> torch.Tensor:
    out = np.zeros((len(rows), length), dtype=np.int64)
    for index, row in enumerate(rows):
        row = list(row)[-length:]
        if row:
            out[index, -len(row):] = np.asarray(row) + 1
    return torch.from_numpy(out)


class SASRecRecommender:
    def __init__(self, model: SASRec, device: str = "cpu", name: str = "SASRec"):
        self.name = name
        self.model = model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def recommend(self, request: Request, k: int) -> Recommendation:
        sequence = _left_pad([request.history], self.model.max_length).to(self.device)
        hidden = self.model(sequence)[:, -1, :]
        scores = self.model.scores(hidden)[0]
        return Recommendation(items=torch.topk(scores, k).indices.tolist())


@torch.no_grad()
def _validate(model: SASRec, requests: Sequence[Tuple[int, List[int], int]], device: str,
              batch_size: int = 512, k: int = 10) -> float:
    model.eval()
    total = 0.0
    for start in range(0, len(requests), batch_size):
        chunk = requests[start:start + batch_size]
        sequence = _left_pad([history for _, history, _ in chunk], model.max_length).to(device)
        scores = model.scores(model(sequence)[:, -1, :])
        top = torch.topk(scores, k).indices.tolist()
        total += sum(ndcg_at_k(items, target, k) for items, (_, _, target) in zip(top, chunk))
    return total / max(1, len(requests))


def train_sasrec(dataset: SequentialDataset, device: str = "cpu", dim: int = 64,
                 heads: int = 2, layers: int = 2, dropout: float = 0.2, epochs: int = 200,
                 batch_size: int = 256, learning_rate: float = 1e-3, patience: int = 10,
                 seed: int = 0, max_valid: Optional[int] = None, verbose: bool = False) -> SASRec:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    length = dataset.max_history
    model = SASRec(dataset.num_items, length, dim, heads, layers, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    sequences = [history for history in dataset.train if len(history) >= 2]
    valid = dataset.valid_requests()
    if max_valid:
        valid = valid[:max_valid]
    best_score, best_state, stale = -1.0, None, 0
    for epoch in range(epochs):
        model.train()
        order = list(range(len(sequences)))
        rng.shuffle(order)
        for start in range(0, len(order), batch_size):
            rows = [sequences[i][-(length + 1):] for i in order[start:start + batch_size]]
            padded = _left_pad(rows, length + 1).to(device)
            inputs, targets = padded[:, :-1], padded[:, 1:]
            logits = model.scores(model(inputs))
            loss = F.cross_entropy(logits.reshape(-1, model.num_items),
                                   (targets - 1).reshape(-1), ignore_index=-1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = _validate(model, valid, device)
        if verbose:
            print(f"[sasrec] epoch {epoch} valid ndcg@10 {score:.4f}")
        if score > best_score:
            best_score, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    model.best_valid_ndcg = best_score
    return model
