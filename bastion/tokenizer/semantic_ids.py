from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class SemanticIdSpace:
    def __init__(self, semantic_levels: int, codebook_size: int, disambiguation_size: int):
        self.semantic_levels = semantic_levels
        self.codebook_size = codebook_size
        self.disambiguation_size = disambiguation_size
        self.num_levels = semantic_levels + 1
        self.level_sizes = [codebook_size] * semantic_levels + [disambiguation_size]
        self.offsets: List[int] = []
        running = 2
        for size in self.level_sizes:
            self.offsets.append(running)
            running += size
        self.vocab_size = running
        self.pad_id = 0
        self.bos_id = 1

    def token(self, level: int, codeword: int) -> int:
        return self.offsets[level] + codeword

    def tokens(self, identifier: Sequence[int]) -> List[int]:
        return [self.token(level, code) for level, code in enumerate(identifier)]

    def level_slice(self, level: int) -> Tuple[int, int]:
        start = self.offsets[level]
        return start, start + self.level_sizes[level]


def max_cluster_size(semantic_codes: np.ndarray) -> int:
    counters: Dict[Tuple[int, ...], int] = {}
    for row in semantic_codes:
        key = tuple(int(c) for c in row)
        counters[key] = counters.get(key, 0) + 1
    return max(counters.values()) if counters else 0


def required_disambiguation_size(semantic_codes: np.ndarray, requested: int,
                                 grow: bool = True) -> int:
    """Return a disambiguation codebook size that keeps identifiers unique.

    The original release wrapped the per-cluster counter with ``% disambiguation_size``, which
    silently assigned the same identifier to two items whenever a semantic cluster held more
    items than codewords.
    """
    largest = max_cluster_size(semantic_codes)
    if largest <= requested:
        return requested
    if not grow:
        raise ValueError(
            f"a semantic prefix is shared by {largest} items but the disambiguation codebook has "
            f"only {requested} entries; identifiers would not be unique. Increase "
            "tokenizer.disambiguation_size or enable tokenizer.grow_disambiguation.")
    size = 1
    while size < largest:
        size *= 2
    warnings.warn(f"largest semantic cluster has {largest} items; growing the disambiguation "
                  f"codebook from {requested} to {size}")
    return size


def assign_disambiguation(semantic_codes: np.ndarray, disambiguation_size: int) -> np.ndarray:
    counters: Dict[Tuple[int, ...], int] = {}
    out = np.zeros(semantic_codes.shape[0], dtype=np.int64)
    for item in range(semantic_codes.shape[0]):
        prefix = tuple(int(c) for c in semantic_codes[item])
        index = counters.get(prefix, 0)
        if index >= disambiguation_size:
            raise ValueError(
                f"semantic prefix {prefix} holds more than {disambiguation_size} items; "
                "call required_disambiguation_size first")
        counters[prefix] = index + 1
        out[item] = index
    return out


def build_identifiers(semantic_codes: np.ndarray, disambiguation_size: int) -> np.ndarray:
    extra = assign_disambiguation(semantic_codes, disambiguation_size)
    return np.concatenate([semantic_codes, extra[:, None]], axis=1)


class TrieNode:
    __slots__ = ("children", "item", "count", "prior", "sorted_codes")

    def __init__(self):
        self.children: Dict[int, "TrieNode"] = {}
        self.item: Optional[int] = None
        self.count: int = 0
        self.prior: float = 0.0
        self.sorted_codes: Optional[List[int]] = None


class IdentifierTrie:
    def __init__(self, identifiers: np.ndarray, space: SemanticIdSpace,
                 popularity: Optional[np.ndarray] = None):
        self.space = space
        self.num_levels = space.num_levels
        self.identifiers = identifiers
        self.root = TrieNode()
        self.item_to_identifier = {int(i): tuple(int(c) for c in identifiers[i])
                                   for i in range(identifiers.shape[0])}
        self.identifier_to_item: Dict[Tuple[int, ...], int] = {}
        weights = popularity if popularity is not None else np.ones(identifiers.shape[0])
        for item in range(identifiers.shape[0]):
            node = self.root
            node.count += 1
            key = tuple(int(c) for c in identifiers[item])
            for code in key:
                child = node.children.get(code)
                if child is None:
                    child = TrieNode()
                    node.children[code] = child
                child.count += 1
                node = child
            if key in self.identifier_to_item:
                raise ValueError(f"items {self.identifier_to_item[key]} and {item} share the "
                                 f"identifier {key}; identifiers must be unique")
            node.item = item
            self.identifier_to_item[key] = item
        self._set_prior(self.root, weights)

    def _set_prior(self, node: TrieNode, weights: np.ndarray) -> float:
        if node.item is not None:
            node.prior = float(weights[node.item]) + 1.0
            return node.prior
        total = 0.0
        for child in node.children.values():
            total += self._set_prior(child, weights)
        node.prior = total
        return total

    def node(self, prefix: Sequence[int]) -> Optional[TrieNode]:
        node = self.root
        for code in prefix:
            node = node.children.get(int(code))
            if node is None:
                return None
        return node

    def allowed(self, prefix: Sequence[int]) -> List[int]:
        node = self.node(prefix)
        if node is None:
            return []
        if node.sorted_codes is None:
            node.sorted_codes = sorted(node.children.keys())
        return node.sorted_codes

    def is_item(self, identifier: Sequence[int]) -> bool:
        return tuple(int(c) for c in identifier) in self.identifier_to_item

    def item_of(self, identifier: Sequence[int]) -> Optional[int]:
        return self.identifier_to_item.get(tuple(int(c) for c in identifier))

    def identifier_of(self, item: int) -> Tuple[int, ...]:
        return self.item_to_identifier[int(item)]

    def completions(self, prefix: Sequence[int]) -> List[Tuple[int, int]]:
        node = self.node(prefix)
        if node is None:
            return []
        out = []
        for code, child in node.children.items():
            if child.item is not None:
                out.append((int(code), int(child.item)))
        return out

    def backfill(self, prefix: Sequence[int], limit: int) -> List[int]:
        node = self.node(prefix)
        if node is None:
            node = self.root
        collected: List[int] = []
        stack = [node]
        while stack and len(collected) < limit:
            current = stack.pop()
            if current.item is not None:
                collected.append(int(current.item))
                continue
            children = sorted(current.children.values(), key=lambda c: c.prior)
            stack.extend(children)
        return collected[:limit]

    def exact_top_k(self, level_scores: List[Dict[int, float]], k: int) -> List[Tuple[float, Tuple[int, ...]]]:
        return _exact_top_k(self.root, level_scores, 0, k)

    def beam_top_k(self, level_scores: List[Dict[int, float]], k: int,
                   default: float = -1e9) -> List[Tuple[float, Tuple[int, ...]]]:
        beams: List[Tuple[float, Tuple[int, ...], TrieNode]] = [(0.0, (), self.root)]
        for level in range(self.num_levels):
            scores = level_scores[level]
            candidates: List[Tuple[float, Tuple[int, ...], TrieNode]] = []
            for score, prefix, node in beams:
                for code, child in node.children.items():
                    candidates.append((score + scores.get(int(code), default),
                                       prefix + (int(code),), child))
            if not candidates:
                return []
            candidates.sort(key=lambda entry: entry[0], reverse=True)
            beams = candidates[:k]
        return [(score, prefix) for score, prefix, _ in beams]


def _exact_top_k(node: TrieNode, level_scores: List[Dict[int, float]], level: int,
                 k: int, default: float = -1e9) -> List[Tuple[float, Tuple[int, ...]]]:
    if node.item is not None or not node.children:
        return [(0.0, ())]
    merged: List[Tuple[float, Tuple[int, ...]]] = []
    scores = level_scores[level]
    for code, child in node.children.items():
        edge = scores.get(int(code), default)
        for score, suffix in _exact_top_k(child, level_scores, level + 1, k, default):
            merged.append((edge + score, (int(code),) + suffix))
    merged.sort(key=lambda entry: entry[0], reverse=True)
    return merged[:k]


def prefix_statistics(identifiers: np.ndarray) -> Dict[str, float]:
    counters: Dict[Tuple[int, ...], int] = {}
    semantic_levels = identifiers.shape[1] - 1
    for row in identifiers:
        key = tuple(int(c) for c in row[:semantic_levels])
        counters[key] = counters.get(key, 0) + 1
    sizes = list(counters.values())
    return {
        "clusters": float(len(sizes)),
        "max_cluster": float(max(sizes)) if sizes else 0.0,
        "mean_cluster": float(sum(sizes)) / max(1, len(sizes)),
    }
