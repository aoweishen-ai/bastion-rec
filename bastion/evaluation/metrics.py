from __future__ import annotations

import math
from typing import Dict, Sequence


def rank_of(ranked_items: Sequence[int], target: int) -> int:
    for position, item in enumerate(ranked_items, start=1):
        if int(item) == int(target):
            return position
    return 0


def recall_at_k(ranked_items: Sequence[int], target: int, k: int) -> float:
    rank = rank_of(ranked_items, target)
    return 1.0 if 0 < rank <= k else 0.0


def ndcg_at_k(ranked_items: Sequence[int], target: int, k: int) -> float:
    rank = rank_of(ranked_items, target)
    if rank == 0 or rank > k:
        return 0.0
    return 1.0 / math.log2(1.0 + rank)


def mrr_at_k(ranked_items: Sequence[int], target: int, k: int) -> float:
    rank = rank_of(ranked_items, target)
    if rank == 0 or rank > k:
        return 0.0
    return 1.0 / rank


def request_metrics(ranked_items: Sequence[int], target: int,
                    cutoffs: Sequence[int]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in cutoffs:
        out[f"recall@{k}"] = recall_at_k(ranked_items, target, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked_items, target, k)
        out[f"mrr@{k}"] = mrr_at_k(ranked_items, target, k)
    return out


def aggregate(records: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not records:
        return {}
    keys = records[0].keys()
    return {key: sum(record[key] for record in records) / len(records) for key in keys}
