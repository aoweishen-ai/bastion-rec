"""Run a recommender over a request stream and record accuracy and cost per request."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..evaluation.metrics import rank_of
from .protocol import Recommendation, Recommender, Request


def _synchronize(device: Optional[str]) -> None:
    if device and device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def latency_summary(latencies_ms: Sequence[float]) -> Dict[str, float]:
    values = np.asarray(latencies_ms, dtype=np.float64)
    if values.size == 0:
        return {}
    return {
        "latency_mean_ms": float(values.mean()),
        "latency_p50_ms": float(np.percentile(values, 50)),
        "latency_p99_ms": float(np.percentile(values, 99)),
    }


def metrics_from_rank(rank: int, cutoffs: Sequence[int]) -> Dict[str, float]:
    """Single-target metrics of Section 5.3 (rank 0 means the target is absent)."""
    out: Dict[str, float] = {}
    for k in cutoffs:
        hit = 0 < rank <= k
        out[f"recall@{k}"] = 1.0 if hit else 0.0
        out[f"ndcg@{k}"] = 1.0 / np.log2(1.0 + rank) if hit else 0.0
        out[f"mrr@{k}"] = 1.0 / rank if hit else 0.0
    return out


@dataclass
class RunResult:
    """Per-request records plus aggregate metrics and cost for one system."""
    name: str
    cutoffs: Sequence[int]
    records: List[Dict[str, Any]] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def metrics(self) -> Dict[str, float]:
        keys = [f"{m}@{k}" for k in self.cutoffs for m in ("recall", "ndcg", "mrr")]
        if not self.records:
            return {key: 0.0 for key in keys}
        return {key: float(np.mean([record[key] for record in self.records])) for key in keys}

    @property
    def cost(self) -> Dict[str, float]:
        out = latency_summary([r["latency_ms"] for r in self.records if "latency_ms" in r])
        numeric = {}
        for record in self.records:
            for key, value in record.get("info", {}).items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric.setdefault(key, []).append(float(value))
        for key, values in numeric.items():
            out[f"mean_{key}"] = float(np.mean(values))
        return out

    def per_user(self, metric: str = "ndcg@10") -> Dict[int, float]:
        return {int(record["user"]): float(record[metric]) for record in self.records}

    def summary(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"system": self.name, "requests": len(self.records)}
        payload.update(self.metrics)
        payload.update(self.cost)
        payload.update({f"meta_{key}": value for key, value in self.meta.items()
                        if isinstance(value, (int, float, str))})
        return payload

    def save(self, directory: str) -> str:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{_slug(self.name)}.jsonl")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"__header__": True, "name": self.name,
                                     "cutoffs": list(self.cutoffs), "meta": self.meta},
                                    default=_json_default) + "\n")
            for record in self.records:
                handle.write(json.dumps(record, default=_json_default) + "\n")
        return path

    @classmethod
    def load(cls, path: str) -> "RunResult":
        with open(path, "r", encoding="utf-8") as handle:
            header = json.loads(handle.readline())
            records = [json.loads(line) for line in handle if line.strip()]
        return cls(name=header["name"], cutoffs=tuple(header["cutoffs"]), records=records,
                   meta=header.get("meta", {}))


def _slug(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in name)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def run(recommender: Recommender, requests: Sequence[Request], targets: Sequence[int],
        cutoffs: Sequence[int] = (5, 10), device: Optional[str] = None,
        warmup: int = 5, measure_latency: bool = True, log_every: int = 0,
        meta: Optional[Dict[str, Any]] = None) -> RunResult:
    """Evaluate ``recommender`` on ``requests``.

    Latency is wall-clock time of one ``recommend`` call at batch size 1, with the accelerator
    synchronized before and after. The first ``warmup`` requests are run once untimed first.
    """
    if len(requests) != len(targets):
        raise ValueError("requests and targets must have the same length")
    k = max(cutoffs)
    for request in list(requests)[:max(0, warmup)]:
        recommender.recommend(request, k)
    result = RunResult(name=recommender.name, cutoffs=tuple(cutoffs), meta=dict(meta or {}))
    for position, (request, target) in enumerate(zip(requests, targets)):
        _synchronize(device)
        start = perf_counter()
        recommendation: Recommendation = recommender.recommend(request, k)
        _synchronize(device)
        elapsed = (perf_counter() - start) * 1000.0
        items = list(recommendation.items)[:k]
        if len(set(items)) != len(items):
            raise ValueError(f"{recommender.name} returned duplicate items for user {request.user}")
        rank = rank_of(items, target)
        record: Dict[str, Any] = {"user": request.user, "target": int(target), "rank": rank,
                                  "history_length": len(request.history)}
        record.update(metrics_from_rank(rank, cutoffs))
        if measure_latency:
            record["latency_ms"] = elapsed
        if recommendation.info:
            record["info"] = recommendation.info
        result.records.append(record)
        if log_every and position % log_every == 0:
            print(f"[bench:{recommender.name}] {position}/{len(requests)}")
    return result
