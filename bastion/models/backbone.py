from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        return self.weight * x * torch.rsqrt(variance + self.eps)


def relative_position_bucket(relative_position: torch.Tensor, bidirectional: bool,
                             num_buckets: int = 32, max_distance: int = 128) -> torch.Tensor:
    buckets = torch.zeros_like(relative_position)
    if bidirectional:
        num_buckets //= 2
        buckets = buckets + (relative_position > 0).long() * num_buckets
        distance = relative_position.abs()
    else:
        distance = (-relative_position).clamp(min=0)
    max_exact = num_buckets // 2
    is_small = distance < max_exact
    large = max_exact + (
        torch.log(distance.float().clamp(min=1) / max_exact)
        / math.log(max_distance / max_exact)
        * (num_buckets - max_exact)
    ).long()
    large = torch.min(large, torch.full_like(large, num_buckets - 1))
    return buckets + torch.where(is_small, distance, large)


class MultiHeadAttention(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, head_dim: int, dropout: float,
                 has_bias: bool = False, bidirectional: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.query = nn.Linear(model_dim, inner, bias=False)
        self.key = nn.Linear(model_dim, inner, bias=False)
        self.value = nn.Linear(model_dim, inner, bias=False)
        self.out = nn.Linear(inner, model_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.scale = head_dim ** -0.5
        self.has_bias = has_bias
        self.bidirectional = bidirectional
        if has_bias:
            self.relative_bias = nn.Embedding(32, num_heads)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def _bias(self, query_len: int, key_len: int, device) -> torch.Tensor:
        context = torch.arange(query_len, device=device)[:, None]
        memory = torch.arange(key_len, device=device)[None, :]
        bucket = relative_position_bucket(memory - context, self.bidirectional)
        values = self.relative_bias(bucket)
        return values.permute(2, 0, 1).unsqueeze(0)

    def forward(self, hidden: torch.Tensor, context: Optional[torch.Tensor] = None,
                mask: Optional[torch.Tensor] = None, causal: bool = False,
                position_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        source = hidden if context is None else context
        query = self._shape(self.query(hidden))
        key = self._shape(self.key(source))
        value = self._shape(self.value(source))
        scores = torch.matmul(query, key.transpose(-1, -2)) * self.scale
        if self.has_bias:
            bias = self._bias(hidden.shape[1], source.shape[1], hidden.device)
            scores = scores + bias
        if position_bias is not None:
            scores = scores + position_bias
        if causal:
            length = hidden.shape[1]
            causal_mask = torch.ones(length, source.shape[1], device=hidden.device, dtype=torch.bool)
            causal_mask = torch.tril(causal_mask)
            scores = scores.masked_fill(~causal_mask, torch.finfo(scores.dtype).min)
        if mask is not None:
            scores = scores.masked_fill(~mask[:, None, None, :], torch.finfo(scores.dtype).min)
        weights = self.dropout(torch.softmax(scores, dim=-1))
        output = torch.matmul(weights, value)
        batch, _, length, _ = output.shape
        output = output.transpose(1, 2).contiguous().view(batch, length, -1)
        return self.out(output)


class FeedForward(nn.Module):
    def __init__(self, model_dim: int, ffn_dim: int, dropout: float):
        super().__init__()
        self.up = nn.Linear(model_dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, model_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.dropout(F.relu(self.up(x))))


class EncoderLayer(nn.Module):
    def __init__(self, model_dim, num_heads, head_dim, ffn_dim, dropout, has_bias):
        super().__init__()
        self.norm_attention = RMSNorm(model_dim)
        self.attention = MultiHeadAttention(model_dim, num_heads, head_dim, dropout,
                                            has_bias=has_bias, bidirectional=True)
        self.norm_ffn = RMSNorm(model_dim)
        self.ffn = FeedForward(model_dim, ffn_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden, mask):
        hidden = hidden + self.dropout(self.attention(self.norm_attention(hidden), mask=mask))
        hidden = hidden + self.dropout(self.ffn(self.norm_ffn(hidden)))
        return hidden


class DecoderLayer(nn.Module):
    def __init__(self, model_dim, num_heads, head_dim, ffn_dim, dropout, has_bias):
        super().__init__()
        self.norm_self = RMSNorm(model_dim)
        self.self_attention = MultiHeadAttention(model_dim, num_heads, head_dim, dropout,
                                                 has_bias=has_bias, bidirectional=False)
        self.norm_cross = RMSNorm(model_dim)
        self.cross_attention = MultiHeadAttention(model_dim, num_heads, head_dim, dropout)
        self.norm_ffn = RMSNorm(model_dim)
        self.ffn = FeedForward(model_dim, ffn_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden, memory, memory_mask):
        hidden = hidden + self.dropout(
            self.self_attention(self.norm_self(hidden), causal=True))
        hidden = hidden + self.dropout(
            self.cross_attention(self.norm_cross(hidden), context=memory, mask=memory_mask))
        hidden = hidden + self.dropout(self.ffn(self.norm_ffn(hidden)))
        return hidden


class SemanticIdGenerator(nn.Module):
    def __init__(self, vocab_size: int, model_dim: int = 128, num_encoder_layers: int = 4,
                 num_decoder_layers: int = 4, num_heads: int = 6, head_dim: int = 64,
                 ffn_dim: int = 1024, dropout: float = 0.1, pad_id: int = 0, bos_id: int = 1):
        super().__init__()
        self.vocab_size = vocab_size
        self.model_dim = model_dim
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.embedding = nn.Embedding(vocab_size, model_dim, padding_idx=pad_id)
        self.encoder_layers = nn.ModuleList([
            EncoderLayer(model_dim, num_heads, head_dim, ffn_dim, dropout, has_bias=(i == 0))
            for i in range(num_encoder_layers)
        ])
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(model_dim, num_heads, head_dim, ffn_dim, dropout, has_bias=(i == 0))
            for i in range(num_decoder_layers)
        ])
        self.encoder_norm = RMSNorm(model_dim)
        self.decoder_norm = RMSNorm(model_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(model_dim, vocab_size, bias=False)

    def encode(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = input_ids != self.pad_id
        hidden = self.dropout(self.embedding(input_ids))
        for layer in self.encoder_layers:
            hidden = layer(hidden, mask)
        return self.encoder_norm(hidden), mask

    def decode(self, memory: torch.Tensor, memory_mask: torch.Tensor,
               decoder_input_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.dropout(self.embedding(decoder_input_ids))
        for layer in self.decoder_layers:
            hidden = layer(hidden, memory, memory_mask)
        hidden = self.decoder_norm(hidden)
        return self.head(hidden)

    def forward(self, input_ids: torch.Tensor, decoder_input_ids: torch.Tensor) -> torch.Tensor:
        memory, memory_mask = self.encode(input_ids)
        return self.decode(memory, memory_mask, decoder_input_ids)

    def request_state(self, memory: torch.Tensor, memory_mask: torch.Tensor
                      ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = memory_mask.unsqueeze(-1).to(memory.dtype)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        last_index = (memory_mask.sum(dim=1) - 1).clamp(min=0)
        last = memory[torch.arange(memory.shape[0], device=memory.device), last_index]
        mean = (memory * mask).sum(dim=1) / lengths
        return last, mean
