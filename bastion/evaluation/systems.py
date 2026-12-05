"""Decoding policies: BASTION, its controls (Section 5.2) and router ablations (Table 10)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from ..inference.menu import ComputeMenu, DecodeSpec


class AllocationPolicy:
    """Decides the decoding configuration of one request.

    ``engine_key`` selects the engine: "bastion" (post-trained generator and refreshed
    verifiers) or "sft" (supervised generator and first-fit verifiers, used by the Group B
    baselines that have no budget-constrained post-training). ``needs_features`` controls
    whether the request is prepared with router features, which cost one extra decoder step.
    """

    def decide(self, engine, prepared) -> Tuple[Optional[int], DecodeSpec]:
        raise NotImplementedError


@dataclass
class StaticPolicy(AllocationPolicy):
    name: str
    fixed_spec: DecodeSpec
    engine_key: str = "sft"
    needs_features: bool = False

    def decide(self, engine, prepared):
        return None, DecodeSpec(**vars(self.fixed_spec))


@dataclass
class MenuPolicy(AllocationPolicy):
    name: str
    menu: ComputeMenu
    config_index: int
    engine_key: str = "bastion"
    needs_features: bool = False

    def decide(self, engine, prepared):
        return self.config_index, self.menu.spec(self.config_index, engine.search)


@dataclass
class MixturePolicy(AllocationPolicy):
    """Request-independent random allocation with fixed configuration frequencies."""
    name: str
    menu: ComputeMenu
    indices: Sequence[int]
    weights: Sequence[float]
    seed: int = 0
    engine_key: str = "bastion"
    needs_features: bool = False

    def __post_init__(self):
        self._rng = random.Random(self.seed)

    def decide(self, engine, prepared):
        index = self._rng.choices(list(self.indices), weights=list(self.weights), k=1)[0]
        return index, self.menu.spec(index, engine.search)


@dataclass
class RouterPolicy(AllocationPolicy):
    """The Lagrangian rule of Eq. (8) with a fixed price."""
    name: str
    menu: ComputeMenu
    price: float
    engine_key: str = "bastion"
    needs_features: bool = True

    def decide(self, engine, prepared):
        index = engine.route(prepared, self.price)
        return index, self.menu.spec(index, engine.search)


@dataclass
class RankedMixturePolicy(AllocationPolicy):
    """Spend a given configuration mix, but place it by a scalar score instead of the router.

    Configurations are ordered by cost; requests whose score falls in the top quantile receive
    the most expensive configuration, and so on, with the quantile boundaries calibrated on
    held-out requests so that the realized frequencies (and hence the nominal mean cost) equal
    ``shares``. Used for the "router -> entropy threshold" and "router -> difficulty
    classifier" rows of Table 10.
    """
    name: str
    menu: ComputeMenu
    shares: Sequence[float]
    score_fn: Callable[[object, object], float]
    thresholds: List[float] = field(default_factory=list)
    order: List[int] = field(default_factory=list)
    engine_key: str = "bastion"
    needs_features: bool = True

    def calibrate(self, scores: Sequence[float]) -> "RankedMixturePolicy":
        self.order = [int(i) for i in np.argsort(self.menu.costs, kind="stable")]
        shares = np.asarray([self.shares[i] for i in self.order], dtype=np.float64)
        shares = shares / max(shares.sum(), 1e-12)
        cumulative = np.cumsum(shares)[:-1]
        values = np.asarray(scores, dtype=np.float64)
        self.thresholds = [float(np.quantile(values, q)) for q in cumulative]
        return self

    def decide(self, engine, prepared):
        score = self.score_fn(engine, prepared)
        position = int(np.searchsorted(np.asarray(self.thresholds), score, side="right"))
        index = self.order[min(position, len(self.order) - 1)]
        return index, self.menu.spec(index, engine.search)


def flat_spec(beam: int, samples: int, verification: int, pool_floor: int,
              vote_pool_size: int, self_consistency: bool = False) -> DecodeSpec:
    return DecodeSpec(beam=beam, samples=samples, verification=verification,
                      contraction=1.0, pool_floor=pool_floor,
                      vote_pool_size=vote_pool_size, self_consistency=self_consistency)


def baseline_policies(search_config) -> Dict[str, AllocationPolicy]:
    """Group B controls at the shared representation (Section 5.2, Table 4).

    All use the supervised generator: TIGER is constrained beam search; TIGER-BS50 widens the
    beam; TIGER-SC runs eight stochastic beam searches of width 10 and takes a majority vote over
    complete identifiers; TIGER-TV adds the terminal listwise verifier and candidate pool.
    """
    vote_pool = search_config.vote_pool_size
    return {
        "TIGER": StaticPolicy("TIGER", flat_spec(20, 1, 0, 20, vote_pool)),
        "TIGER-BS50": StaticPolicy("TIGER-BS50", flat_spec(50, 1, 0, 50, vote_pool)),
        "TIGER-SC": StaticPolicy("TIGER-SC", flat_spec(10, 8, 0, 10, vote_pool,
                                                       self_consistency=True)),
        "TIGER-TV": StaticPolicy("TIGER-TV",
                                 flat_spec(20, 1, 1, search_config.pool_floor, vote_pool)),
        "TIGER-TV-B15": StaticPolicy("TIGER-TV-B15",
                                     flat_spec(15, 1, 1, search_config.pool_floor, vote_pool)),
    }


def flat_beam_policy(name: str, beam: int, search_config, verification: int = 0,
                     samples: int = 1, self_consistency: bool = False) -> StaticPolicy:
    pool_floor = beam if verification == 0 and not self_consistency else search_config.pool_floor
    return StaticPolicy(name, flat_spec(beam, samples, verification, pool_floor,
                                        search_config.vote_pool_size, self_consistency))


def iso_mixture_weights(menu: ComputeMenu, first: str, second: str,
                        target_cost: float) -> Tuple[List[int], List[float]]:
    """Weights of a two-configuration mixture whose nominal mean cost equals ``target_cost``."""
    i, j = menu.index_of(first), menu.index_of(second)
    ci, cj = menu.cost(i), menu.cost(j)
    if abs(ci - cj) < 1e-12:
        return [i, j], [0.5, 0.5]
    weight = float(np.clip((target_cost - cj) / (ci - cj), 0.0, 1.0))
    return [i, j], [weight, 1.0 - weight]


def bastion_policies(menu: ComputeMenu, price: float,
                     mixture_shares: Optional[Sequence[float]] = None,
                     iso_pair: Tuple[str, str] = ("a6", "a8"),
                     iso_weights: Optional[Sequence[float]] = None,
                     seed: int = 0) -> Dict[str, AllocationPolicy]:
    policies: Dict[str, AllocationPolicy] = {
        "BASTION": RouterPolicy("BASTION", menu, price),
        "BASTION-U": MenuPolicy("BASTION-U", menu, menu.most_expensive_index),
    }
    names = {entry.name for entry in menu.entries}
    if set(iso_pair) <= names:
        indices = [menu.index_of(iso_pair[0]), menu.index_of(iso_pair[1])]
        weights = list(iso_weights) if iso_weights is not None else [0.55, 0.45]
        policies["BASTION-U-iso"] = MixturePolicy("BASTION-U-iso", menu, indices, weights, seed)
    if mixture_shares is not None:
        policies["BASTION-R"] = MixturePolicy("BASTION-R", menu, list(range(len(menu))),
                                              list(mixture_shares), seed)
    return policies


def realized_shares(indices: Sequence[int], num_configs: int) -> List[float]:
    counts = np.zeros(num_configs, dtype=np.float64)
    for index in indices:
        counts[int(index)] += 1.0
    if counts.sum() == 0:
        return [1.0 / num_configs] * num_configs
    return (counts / counts.sum()).tolist()


# ---------------------------------------------------------------------- price calibration
class PriceCalibrator:
    """Choose the price lambda at serving time so that the routed mean cost hits a target.

    The router predicts utility gains once per request; for any price the allocation is
    argmax_m(u_m - lambda * C~_m) (Eq. 8), and the resulting mean normalized cost is
    non-increasing in lambda (Proposition 2), so bisection finds the price for a target.
    """

    def __init__(self, engine, requests: Sequence[Tuple[Sequence[int], int]]):
        rows = []
        with torch.no_grad():
            for history, _ in requests:
                prepared = engine.prepare(history)
                rows.append(engine.predicted_utilities(prepared).detach().cpu().numpy())
        self.utilities = np.stack(rows) if rows else np.zeros((0, len(engine.menu)))
        self.costs = np.asarray(engine.menu.normalized_costs, dtype=np.float64)
        self.max_cost = float(engine.menu.max_cost)

    def mean_cost(self, price: float) -> float:
        if self.utilities.shape[0] == 0:
            return 0.0
        choice = np.argmax(self.utilities - price * self.costs[None, :], axis=1)
        return float(self.costs[choice].mean())

    def shares(self, price: float) -> List[float]:
        choice = np.argmax(self.utilities - price * self.costs[None, :], axis=1)
        return realized_shares(choice.tolist(), len(self.costs))

    def price_for(self, target_ms: float, iterations: int = 60) -> float:
        target = target_ms / self.max_cost
        low, high = 0.0, 1.0
        while self.mean_cost(high) > target and high < 1e6:
            high *= 2.0
        if self.mean_cost(0.0) <= target:
            return 0.0
        for _ in range(iterations):
            middle = 0.5 * (low + high)
            if self.mean_cost(middle) > target:
                low = middle
            else:
                high = middle
        return high


# ---------------------------------------------------------------------- scalar allocation scores
def entropy_score(engine, prepared) -> float:
    return float(prepared.entropy)


class DifficultyClassifier(torch.nn.Module):
    """Predicts from the router features whether the cheapest configuration misses the target.

    This is the "router -> difficulty classifier" control of Remark 1: it ranks requests by
    predicted difficulty (low base accuracy) instead of by predicted gain.
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(input_dim, hidden_dim), torch.nn.GELU(),
                                       torch.nn.Linear(hidden_dim, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)

    def score(self, engine, prepared) -> float:
        with torch.no_grad():
            return float(torch.sigmoid(self(prepared.features)).item())


def fit_difficulty_classifier(engine, requests: Sequence[Tuple[Sequence[int], int]],
                              cutoff: int = 10, epochs: int = 50, seed: int = 0
                              ) -> DifficultyClassifier:
    from .metrics import ndcg_at_k

    torch.manual_seed(seed)
    menu = engine.menu
    reference = menu.reference_index
    features, labels = [], []
    with torch.no_grad():
        for history, target in requests:
            prepared = engine.prepare(history)
            result = engine.decode(prepared, menu.spec(reference, engine.search))
            features.append(prepared.features[0].detach())
            labels.append(1.0 if ndcg_at_k(result.items, target, cutoff) == 0.0 else 0.0)
    model = DifficultyClassifier(features[0].shape[0]).to(engine.device)
    x = torch.stack(features)
    y = torch.tensor(labels, dtype=torch.float32, device=engine.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    return model
