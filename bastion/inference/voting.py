from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import torch

from ..tokenizer.semantic_ids import IdentifierTrie


def decode_weights(log_likelihoods: torch.Tensor, verifier_log_sigma: torch.Tensor,
                   num_levels: int, sharpness: float, fusion_weight: float) -> torch.Tensor:
    payload = sharpness * (log_likelihoods / num_levels + fusion_weight * verifier_log_sigma)
    payload = payload - payload.max()
    weights = torch.exp(payload)
    return weights / weights.sum().clamp_min(1e-12)


def position_marginals(identifiers: Sequence[Tuple[int, ...]], weights: torch.Tensor,
                       level_sizes: Sequence[int]) -> List[Dict[int, float]]:
    marginals: List[Dict[int, float]] = [dict() for _ in level_sizes]
    for index, identifier in enumerate(identifiers):
        weight = float(weights[index].item())
        for level, code in enumerate(identifier):
            marginals[level][int(code)] = marginals[level].get(int(code), 0.0) + weight
    return marginals


def marginal_log_scores(marginals: Sequence[Dict[int, float]],
                        epsilon: float) -> List[Dict[int, float]]:
    out: List[Dict[int, float]] = []
    for level in marginals:
        out.append({code: math.log(value + epsilon) for code, value in level.items()})
    return out


def project_to_trie(trie: IdentifierTrie, level_scores: Sequence[Dict[int, float]],
                    top_k: int, epsilon: float, exact: bool
                    ) -> List[Tuple[float, Tuple[int, ...]]]:
    default = math.log(epsilon)
    scores = [dict(level) for level in level_scores]
    if exact:
        return trie.exact_top_k(_with_default(scores, default), top_k)
    return trie.beam_top_k(_with_default(scores, default), top_k, default=default)


def _with_default(scores: List[Dict[int, float]], default: float) -> List[Dict[int, float]]:
    wrapped = []
    for level in scores:
        container = _DefaultDict(default)
        container.update(level)
        wrapped.append(container)
    return wrapped


class _DefaultDict(dict):
    def __init__(self, default: float):
        super().__init__()
        self.default = default

    def get(self, key, default=None):
        return super().get(key, self.default)


def consistency_vote(trie: IdentifierTrie, identifiers: Sequence[Tuple[int, ...]],
                     log_likelihoods: torch.Tensor, verifier_log_sigma: torch.Tensor,
                     level_sizes: Sequence[int], num_levels: int, sharpness: float,
                     fusion_weight: float, epsilon: float, top_k: int,
                     exact: bool = False) -> List[Tuple[float, Tuple[int, ...]]]:
    if not identifiers:
        return []
    weights = decode_weights(log_likelihoods, verifier_log_sigma, num_levels,
                             sharpness, fusion_weight)
    marginals = position_marginals(identifiers, weights, level_sizes)
    level_scores = marginal_log_scores(marginals, epsilon)
    return project_to_trie(trie, level_scores, top_k, epsilon, exact)


def identifier_vote(identifiers: Sequence[Tuple[int, ...]], weights: torch.Tensor,
                    top_k: int) -> List[Tuple[float, Tuple[int, ...]]]:
    """Weighted vote over complete identifiers (the "whole-identifier vote" ablation).

    Unlike :func:`consistency_vote` it cannot recombine codewords from different samples, so it
    only ever returns identifiers that were actually sampled.
    """
    totals: Dict[Tuple[int, ...], float] = {}
    for index, identifier in enumerate(identifiers):
        key = tuple(int(c) for c in identifier)
        totals[key] = totals.get(key, 0.0) + float(weights[index].item())
    ranked = sorted(totals.items(), key=lambda entry: entry[1], reverse=True)
    return [(math.log(score + 1e-12), identifier) for identifier, score in ranked[:top_k]]


def majority_vote(decodes: Sequence[Sequence[Tuple[Tuple[int, ...], float]]]
                  ) -> List[Tuple[Tuple[int, ...], int, float]]:
    """Self-consistency over complete identifiers (TIGER-SC).

    ``decodes`` holds, for every independent decode, its returned (identifier, log-likelihood)
    pairs. Identifiers are ranked by the number of decodes that returned them, with ties broken
    by mean log-likelihood. Returns (identifier, votes, mean log-likelihood).
    """
    votes: Dict[Tuple[int, ...], int] = {}
    loglik: Dict[Tuple[int, ...], List[float]] = {}
    for decode in decodes:
        seen = set()
        for identifier, value in decode:
            key = tuple(int(c) for c in identifier)
            if key in seen:
                continue
            seen.add(key)
            votes[key] = votes.get(key, 0) + 1
            loglik.setdefault(key, []).append(float(value))
    ranked = sorted(votes, key=lambda key: (votes[key], sum(loglik[key]) / len(loglik[key])),
                    reverse=True)
    return [(key, votes[key], sum(loglik[key]) / len(loglik[key])) for key in ranked]
