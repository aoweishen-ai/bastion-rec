"""Evaluation of BASTION policies through the generic benchmark runner, plus the analyses of
Sections 5.8 (router behaviour) and 5.9 (prefix retention)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..bench.protocol import Recommendation, Request, as_requests, targets_of
from ..bench.runner import RunResult, run
from ..inference.engine import BastionEngine
from ..inference.menu import DecodeSpec
from .cost import FlopCounter
from .systems import AllocationPolicy


class EngineRecommender:
    """Adapts an engine plus an allocation policy to the benchmark ``Recommender`` protocol."""

    def __init__(self, engine: BastionEngine, policy: AllocationPolicy, seed: int = 0):
        self.name = policy.name
        self.engine = engine
        self.policy = policy
        self.seed = seed
        self.generator = torch.Generator(device=engine.device)
        self.generator.manual_seed(seed)

    @torch.no_grad()
    def recommend(self, request: Request, k: int) -> Recommendation:
        engine = self.engine
        prepared = engine.prepare(request.history, with_features=self.policy.needs_features)
        index, spec = self.policy.decide(engine, prepared)
        result = engine.decode(prepared, spec, self.generator)
        info: Dict[str, float] = {
            "tokens": result.decoded_tokens,
            "beam_initial": spec.beam,
            "beam_effective": result.decoded_tokens / engine.num_levels,
            "samples": spec.samples,
            "verification": spec.verification,
            "verifier_calls": result.verifier_calls,
            "pool": result.pool_size,
            "backfilled": int(result.backfilled),
        }
        if index is not None:
            info["config"] = int(index)
            info["nominal_cost_ms"] = engine.menu.cost(index)
        if prepared.entropy is not None:
            info["entropy"] = float(prepared.entropy)
        if prepared.features is not None and engine.router is not None:
            info["predicted_gain_max"] = float(engine.predicted_utilities(prepared).max().item())
        return Recommendation(items=list(result.items[:k]), info=info)

    @torch.no_grad()
    def flops(self, request: Request) -> float:
        counter = FlopCounter()
        if not counter.available():
            return float("nan")
        generator = torch.Generator(device=self.engine.device)
        generator.manual_seed(self.seed)
        with counter:
            prepared = self.engine.prepare(request.history,
                                           with_features=self.policy.needs_features)
            _, spec = self.policy.decide(self.engine, prepared)
            self.engine.decode(prepared, spec, generator)
        return counter.total()


def evaluate_policy(engine: BastionEngine, policy: AllocationPolicy,
                    rows: Sequence[Tuple[int, Sequence[int], int]],
                    cutoffs: Sequence[int] = (5, 10), seed: int = 0, warmup: int = 5,
                    flops_requests: int = 0, log_every: int = 0,
                    meta: Optional[Dict[str, object]] = None) -> RunResult:
    recommender = EngineRecommender(engine, policy, seed=seed)
    requests = as_requests(rows)
    result = run(recommender, requests, targets_of(rows), cutoffs=cutoffs, device=engine.device,
                 warmup=warmup, log_every=log_every, meta=meta)
    if flops_requests:
        values = [recommender.flops(request) for request in requests[:flops_requests]]
        values = [value for value in values if np.isfinite(value)]
        if values:
            result.meta["gflops"] = float(np.mean(values)) / 1e9
    return result


def allocations(result: RunResult) -> List[int]:
    return [int(record["info"]["config"]) for record in result.records
            if "info" in record and "config" in record["info"]]


# ---------------------------------------------------------------------- Section 5.8
def stratify_requests(rows: Sequence[Tuple[int, Sequence[int], int]], popularity: np.ndarray,
                      engine: Optional[BastionEngine] = None) -> Dict[str, List[int]]:
    """Request strata of Table 11, as indices into ``rows``."""
    lengths = np.array([len(history) for _, history, _ in rows])
    targets = np.array([target for _, _, target in rows])
    order = np.argsort(-popularity, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(popularity))
    head_cut = max(1, int(0.1 * len(popularity)))
    tail_cut = max(1, int(0.5 * len(popularity)))
    strata: Dict[str, List[int]] = {
        "cold (<=5)": [i for i in range(len(rows)) if lengths[i] <= 5],
        "medium (6-15)": [i for i in range(len(rows)) if 6 <= lengths[i] <= 15],
        "long (>15)": [i for i in range(len(rows)) if lengths[i] > 15],
        "tail items (bottom 50%)": [i for i in range(len(rows)) if rank[targets[i]] >= tail_cut],
        "head items (top 10%)": [i for i in range(len(rows)) if rank[targets[i]] < head_cut],
    }
    if engine is not None:
        drift = np.array([engine.drift(history) for _, history, _ in rows])
        eligible = np.array([len(history) >= 4 for _, history, _ in rows])
        if eligible.any():
            low, high = np.quantile(drift[eligible], [1 / 3, 2 / 3])
            strata["drift high (top tercile)"] = [i for i in range(len(rows))
                                                  if eligible[i] and drift[i] >= high]
            strata["drift low (bottom tercile)"] = [i for i in range(len(rows))
                                                    if eligible[i] and drift[i] <= low]
    return strata


def stratified_metric(result: RunResult, strata: Dict[str, List[int]],
                      metric: str = "ndcg@10") -> Dict[str, float]:
    values = [record[metric] for record in result.records]
    return {name: (float(np.mean([values[i] for i in indices])) if indices else float("nan"))
            for name, indices in strata.items()}


def stratified_compute(result: RunResult, strata: Dict[str, List[int]]) -> Dict[str, Dict[str, float]]:
    out = {}
    for name, indices in strata.items():
        records = [result.records[i].get("info", {}) for i in indices]
        out[name] = {
            "beam_initial": float(np.mean([r.get("beam_initial", np.nan) for r in records]))
            if records else float("nan"),
            "verifier_calls": float(np.mean([r.get("verifier_calls", np.nan) for r in records]))
            if records else float("nan"),
        }
    return out


def utility_entropy_crosstab(adaptive: RunResult, cheapest: RunResult, menu,
                             metric: str = "ndcg@10") -> List[Dict[str, object]]:
    """Table 12: allocated normalized cost and realized gain over the cheapest configuration,
    by tercile of first-level entropy and of predicted marginal utility."""
    base = {record["user"]: record[metric] for record in cheapest.records}
    rows = []
    for record in adaptive.records:
        info = record.get("info", {})
        if "entropy" not in info or "predicted_gain_max" not in info or "config" not in info:
            continue
        rows.append((info["entropy"], info["predicted_gain_max"],
                     float(menu.normalized_cost(int(info["config"]))),
                     record[metric] - base.get(record["user"], 0.0)))
    if not rows:
        return []
    data = np.asarray(rows, dtype=np.float64)

    def terciles(column):
        low, high = np.quantile(column, [1 / 3, 2 / 3])
        return np.where(column <= low, 0, np.where(column <= high, 1, 2))

    entropy_bin, utility_bin = terciles(data[:, 0]), terciles(data[:, 1])
    names = ["low", "mid", "high"]
    table = []
    for e in range(3):
        for u in range(3):
            mask = (entropy_bin == e) & (utility_bin == u)
            table.append({
                "entropy_tercile": names[e], "utility_tercile": names[u],
                "requests": int(mask.sum()),
                "normalized_cost": float(data[mask, 2].mean()) if mask.any() else float("nan"),
                "gain": float(data[mask, 3].mean()) if mask.any() else float("nan"),
            })
    return table


# ---------------------------------------------------------------------- Section 5.9
@torch.no_grad()
def prefix_retention(engine: BastionEngine, rows: Sequence[Tuple[int, Sequence[int], int]],
                     beam: int, use_verifier: bool, reference_width: int = 200
                     ) -> Dict[str, float]:
    """Ground-truth prefix retention by level (Figure 4a).

    The denominator is the reference-reachable subset: requests whose target appears in a flat
    width-``reference_width`` trie-constrained beam of the same checkpoint. Retention at level
    l < L is measured on the hypotheses the beam keeps at level l, and at level L on the
    candidate pool.
    """
    reference_spec = DecodeSpec(beam=reference_width, samples=1, verification=0,
                                contraction=1.0, pool_floor=reference_width,
                                vote_pool_size=engine.search.vote_pool_size)
    spec = DecodeSpec(beam=beam, samples=1, verification=2 if use_verifier else 0,
                      contraction=engine.search.contraction,
                      pool_floor=engine.search.pool_floor,
                      vote_pool_size=engine.search.vote_pool_size)
    retained = np.zeros(engine.num_levels)
    reachable = 0
    for _, history, target in rows:
        prepared = engine.prepare(history, with_features=False)
        reference = engine.decode(prepared, reference_spec)
        if target not in {entry.item for entry in reference.pool if entry.source != "backfill"}:
            continue
        reachable += 1
        result = engine.decode(prepared, spec)
        identifier = engine.trie.identifier_of(int(target))
        for level, prefixes in enumerate(result.level_prefixes):
            if identifier[:level + 1] in set(prefixes):
                retained[level] += 1.0
        pool = {entry.identifier for entry in result.pool if entry.source != "backfill"}
        if identifier in pool:
            retained[engine.num_levels - 1] += 1.0
    out = {f"retention@level{level + 1}": float(retained[level] / max(1, reachable))
           for level in range(engine.num_levels)}
    out["reachable_share"] = reachable / max(1, len(rows))
    out["reachable_requests"] = float(reachable)
    return out
