"""The interface a model implements to be benchmarked.

A recommender only has to map a request (a user and their interaction history) to a ranked
list of item indices. The benchmark never shows it the held-out target. Optional metadata
returned with the list (for example the decoding configuration an adaptive method chose) is
stored with the per-request record so that it can be analysed later.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class Request:
    user: int
    history: Sequence[int]


@dataclass
class Recommendation:
    items: List[int]
    info: Dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Recommender(Protocol):
    """Anything with a ``name`` and a ``recommend`` method can be benchmarked."""

    name: str

    def recommend(self, request: Request, k: int) -> Recommendation:
        ...


class FunctionRecommender:
    """Wrap a plain function ``f(history, k) -> list of item indices``."""

    def __init__(self, name: str, function, needs_user: bool = False):
        self.name = name
        self.function = function
        self.needs_user = needs_user

    def recommend(self, request: Request, k: int) -> Recommendation:
        if self.needs_user:
            items = self.function(request.user, list(request.history), k)
        else:
            items = self.function(list(request.history), k)
        return Recommendation(items=[int(i) for i in items])


def as_requests(rows: Sequence[Any]) -> List[Request]:
    """Convert ``(user, history, target)`` triples from a dataset into requests."""
    return [Request(user=int(user), history=tuple(history)) for user, history, _ in rows]


def targets_of(rows: Sequence[Any]) -> List[int]:
    return [int(target) for _, _, target in rows]


def optional_float(value: Optional[float]) -> Optional[float]:
    return None if value is None else float(value)
