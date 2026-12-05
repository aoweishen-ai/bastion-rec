from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..evaluation.metrics import ndcg_at_k
from ..inference.engine import BastionEngine
from ..inference.menu import ComputeMenu


@dataclass
class LadderRecord:
    history: List[int]
    target: int
    utilities: np.ndarray
    statistics: np.ndarray
    features: np.ndarray


@dataclass
class LoggedRecord:
    history: List[int]
    target: int
    action: int
    propensity: float
    utility: float
    features: np.ndarray


def split_requests(requests: Sequence[Tuple[Sequence[int], int]], fraction: float,
                   seed: int) -> Tuple[List, List]:
    indices = list(range(len(requests)))
    random.Random(seed).shuffle(indices)
    cut = int(round(fraction * len(indices)))
    ladder = [requests[index] for index in indices[:cut]]
    logged = [requests[index] for index in indices[cut:]]
    return ladder, logged


@torch.no_grad()
def collect_ladder(engine: BastionEngine, requests: Sequence[Tuple[Sequence[int], int]],
                   menu: ComputeMenu, cutoff: int = 10,
                   max_requests: Optional[int] = None,
                   log_every: int = 0, seed: int = 0) -> List[LadderRecord]:
    """Decode every request under every menu configuration (stage 2 of Table 2).

    Must run after the verifiers are fitted: configurations with verification depth >= 1 use
    them, so a ladder collected earlier would record utilities of untrained verifiers.
    """
    selected = list(requests)[:max_requests] if max_requests else list(requests)
    records: List[LadderRecord] = []
    generator = torch.Generator(device=engine.device)
    generator.manual_seed(seed)
    for index, (history, target) in enumerate(selected):
        prepared = engine.prepare(history)
        utilities = np.zeros(len(menu), dtype=np.float32)
        for config in range(len(menu)):
            result = engine.decode(prepared, menu.spec(config, engine.search), generator)
            utilities[config] = ndcg_at_k(result.items, target, cutoff)
        records.append(LadderRecord(
            history=list(history), target=int(target), utilities=utilities,
            statistics=prepared.statistics.squeeze(0).cpu().numpy(),
            features=prepared.features.squeeze(0).cpu().numpy(),
        ))
        if log_every and index % log_every == 0:
            print(f"[ladder] request {index}/{len(selected)}")
    return records


@torch.no_grad()
def collect_logged(engine: BastionEngine, requests: Sequence[Tuple[Sequence[int], int]],
                   menu: ComputeMenu, price: float, epsilon: float, seed: int,
                   cutoff: int = 10, max_requests: Optional[int] = None,
                   log_every: int = 0) -> List[LoggedRecord]:
    selected = list(requests)[:max_requests] if max_requests else list(requests)
    rng = random.Random(seed)
    generator = torch.Generator(device=engine.device)
    generator.manual_seed(seed)
    size = len(menu)
    records: List[LoggedRecord] = []
    for index, (history, target) in enumerate(selected):
        prepared = engine.prepare(history)
        greedy = engine.route(prepared, price)
        probabilities = [epsilon / size] * size
        probabilities[greedy] += 1.0 - epsilon
        action = rng.choices(range(size), weights=probabilities, k=1)[0]
        result = engine.decode(prepared, menu.spec(action, engine.search), generator)
        records.append(LoggedRecord(
            history=list(history), target=int(target), action=int(action),
            propensity=float(probabilities[action]),
            utility=ndcg_at_k(result.items, target, cutoff),
            features=prepared.features.squeeze(0).cpu().numpy(),
        ))
        if log_every and index % log_every == 0:
            print(f"[logged] request {index}/{len(selected)}")
    return records


def configuration_weights(records: Sequence[LadderRecord], num_configs: int,
                          router_choices: Optional[Sequence[int]] = None) -> np.ndarray:
    counts = np.ones(num_configs, dtype=np.float64)
    if router_choices:
        for choice in router_choices:
            counts[int(choice)] += 1.0
    weights = counts.sum() / (num_configs * counts)
    return weights / weights.mean()
