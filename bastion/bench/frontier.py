"""Accuracy-versus-cost frontiers and the budget-aligned gain (Section 5.3, "Joint")."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence


@dataclass
class OperatingPoint:
    system: str
    knob: str
    cost: float          # mean latency in ms unless stated otherwise
    quality: float       # usually NDCG@10
    extra: Optional[Dict[str, float]] = None


def pareto_front(points: Sequence[OperatingPoint]) -> List[OperatingPoint]:
    """Points not dominated by any cheaper-or-equal point of higher quality, sorted by cost."""
    ordered = sorted(points, key=lambda point: (point.cost, -point.quality))
    front: List[OperatingPoint] = []
    best = float("-inf")
    for point in ordered:
        if point.quality > best:
            front.append(point)
            best = point.quality
    return front


def interpolate(points: Sequence[OperatingPoint], cost: float) -> Optional[float]:
    """Quality of a method's own frontier at ``cost``, by linear interpolation between adjacent
    operating points; ``None`` outside the measured range (no extrapolation)."""
    ordered = sorted(points, key=lambda point: point.cost)
    if not ordered or cost < ordered[0].cost or cost > ordered[-1].cost:
        return None
    for left, right in zip(ordered, ordered[1:]):
        if left.cost <= cost <= right.cost:
            if right.cost == left.cost:
                return max(left.quality, right.quality)
            share = (cost - left.cost) / (right.cost - left.cost)
            return left.quality + share * (right.quality - left.quality)
    return ordered[-1].quality if cost == ordered[-1].cost else None


def upper_envelope(frontiers: Mapping[str, Sequence[OperatingPoint]], cost: float
                   ) -> Optional[float]:
    values = [interpolate(points, cost) for points in frontiers.values()]
    values = [value for value in values if value is not None]
    return max(values) if values else None


def budget_aligned_gain(ours: Sequence[OperatingPoint],
                        references: Mapping[str, Sequence[OperatingPoint]],
                        cost: float) -> Optional[float]:
    """BAG(C) = Q_ours(C) - max_ref Q_ref(C), both read off interpolated frontiers."""
    mine = interpolate(ours, cost)
    theirs = upper_envelope(references, cost)
    if mine is None or theirs is None:
        return None
    return mine - theirs


def frontier_table(frontiers: Mapping[str, Sequence[OperatingPoint]]) -> List[Dict[str, object]]:
    rows = []
    for name, points in frontiers.items():
        for point in sorted(points, key=lambda p: p.cost):
            row = {"system": name, "knob": point.knob, "cost": point.cost,
                   "quality": point.quality}
            if point.extra:
                row.update(point.extra)
            rows.append(row)
    return rows


def plot_frontiers(frontiers: Mapping[str, Sequence[OperatingPoint]], path: str,
                   xlabel: str = "mean latency (ms)", ylabel: str = "NDCG@10") -> Optional[str]:
    """Write a PNG of the frontiers if matplotlib is installed; return its path or None."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    figure, axis = plt.subplots(figsize=(6.0, 4.0))
    for name, points in frontiers.items():
        ordered = sorted(points, key=lambda p: p.cost)
        axis.plot([p.cost for p in ordered], [p.quality for p in ordered], marker="o",
                  linewidth=1.5, markersize=4, label=name)
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.3)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path
