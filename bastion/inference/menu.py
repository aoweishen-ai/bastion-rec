from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from ..config import MenuEntry


@dataclass
class DecodeSpec:
    beam: int
    samples: int
    verification: int
    contraction: float
    pool_floor: int
    vote_pool_size: int
    stochastic: bool = False
    # TIGER-SC: S independent stochastic beam searches of width ``beam`` whose final beams are
    # merged by majority vote over complete identifiers (Section 5.2, Group B).
    self_consistency: bool = False

    @property
    def use_level_verifier(self) -> bool:
        return self.verification == 2

    @property
    def use_terminal_verifier(self) -> bool:
        return self.verification >= 1


class ComputeMenu:
    def __init__(self, entries: Sequence[MenuEntry]):
        self.entries: List[MenuEntry] = list(entries)
        costs = np.array([entry.cost_ms for entry in self.entries], dtype=np.float64)
        self.costs = costs
        self.reference_index = int(np.argmin(costs))
        self.most_expensive_index = int(np.argmax(costs))
        self.max_cost = float(costs[self.most_expensive_index])
        self.normalized_costs = costs / self.max_cost

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> MenuEntry:
        return self.entries[index]

    @property
    def names(self) -> List[str]:
        return [entry.name for entry in self.entries]

    def spec(self, index: int, search_config) -> DecodeSpec:
        entry = self.entries[index]
        return DecodeSpec(
            beam=entry.beam,
            samples=entry.samples,
            verification=entry.verification,
            contraction=search_config.contraction,
            pool_floor=search_config.pool_floor,
            vote_pool_size=search_config.vote_pool_size,
        )

    def normalized_cost(self, index: int) -> float:
        return float(self.normalized_costs[index])

    def cost(self, index: int) -> float:
        return float(self.costs[index])

    def normalized_target(self, target_ms: float) -> float:
        return target_ms / self.max_cost

    def feasible_interval(self) -> tuple:
        return float(self.costs.min()), float(self.costs.max())

    def index_of(self, name: str) -> int:
        for index, entry in enumerate(self.entries):
            if entry.name == name:
                return index
        raise KeyError(f"no menu entry named {name}")


def beam_schedule(beam: int, num_levels: int, contraction: float, min_beam: int) -> List[int]:
    schedule = []
    for level in range(num_levels):
        width = int(np.ceil(beam * (contraction ** level)))
        schedule.append(max(min_beam, width))
    return schedule
