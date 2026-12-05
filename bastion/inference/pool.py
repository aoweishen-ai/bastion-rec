from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ..tokenizer.semantic_ids import IdentifierTrie


@dataclass
class PoolEntry:
    identifier: Tuple[int, ...]
    item: int
    loglik: float
    fused: float
    source: str = "beam"   # beam | vote | sample | backfill


def build_pool(trie: IdentifierTrie, beam_entries: Sequence[PoolEntry],
               vote_entries: Sequence[PoolEntry]) -> List[PoolEntry]:
    merged: Dict[Tuple[int, ...], PoolEntry] = {}
    for entry in list(beam_entries) + list(vote_entries):
        current = merged.get(entry.identifier)
        if current is None or entry.fused > current.fused:
            merged[entry.identifier] = entry
    return list(merged.values())


def backfill_pool(trie: IdentifierTrie, pool: List[PoolEntry],
                  best_prefix: Sequence[int], list_length: int) -> List[PoolEntry]:
    if len(pool) >= list_length:
        return pool
    present = {entry.item for entry in pool}
    missing = list_length - len(pool)
    floor = min((entry.fused for entry in pool), default=0.0)
    extra = trie.backfill(best_prefix, missing + len(present))
    rank = 0
    for item in extra:
        if len(pool) >= list_length:
            break
        if item in present:
            continue
        rank += 1
        pool.append(PoolEntry(
            identifier=trie.identifier_of(item),
            item=item,
            loglik=floor - rank,
            fused=floor - rank,
            source="backfill",
        ))
        present.add(item)
    if len(pool) < list_length:
        for item in trie.backfill((), list_length - len(pool) + len(present)):
            if len(pool) >= list_length:
                break
            if item in present:
                continue
            rank += 1
            pool.append(PoolEntry(
                identifier=trie.identifier_of(item),
                item=item,
                loglik=floor - rank,
                fused=floor - rank,
                source="backfill",
            ))
            present.add(item)
    return pool


def rank_pool(pool: Sequence[PoolEntry], num_levels: int, rerank: bool,
              terminal_scores: Optional[torch.Tensor], mix: float) -> List[int]:
    normalized = torch.tensor([entry.fused / num_levels for entry in pool])
    if rerank and terminal_scores is not None:
        combined = mix * normalized + (1.0 - mix) * terminal_scores.detach().cpu()
    else:
        combined = torch.tensor([entry.loglik / num_levels for entry in pool])
    order = torch.argsort(combined, descending=True).tolist()
    return [pool[index].item for index in order]
