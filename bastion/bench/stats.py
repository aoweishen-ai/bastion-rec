"""Paired significance testing across systems, users and seeds (Section 5.4, "Significance").

Inputs are per-request metric values keyed by user, one mapping per seed. Two systems are
compared on the users they both evaluated:

* ``delta[u, s]`` = metric of system A minus system B for user ``u`` under seed ``s``;
* a two-sided paired t-test of the seed-averaged differences ``mean_s delta[u, s]`` over users;
* a standard error of the mean difference that is cluster-robust in two dimensions, users and
  seeds (Cameron, Gelbach and Miller, 2011), since all users under one seed share a tokenizer
  and an initialization;
* a bias-corrected bootstrap interval over users (Efron and Tibshirani, 1994).

Only the standard library and NumPy are required. When SciPy is installed, Student-t
quantiles and p-values are used; otherwise the normal approximation, which is accurate for the
thousands of users of the benchmarks but not for a handful.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .runner import RunResult

_NORMAL = NormalDist()


def _t_sf_two_sided(t: float, df: int) -> float:
    try:
        from scipy import stats

        return float(2.0 * stats.t.sf(abs(t), df))
    except Exception:
        return float(math.erfc(abs(t) / math.sqrt(2.0)))


def _t_quantile(probability: float, df: int) -> float:
    try:
        from scipy import stats
    except Exception as error:
        raise RuntimeError("small_sample=True needs SciPy (pip install scipy)") from error
    return float(stats.t.ppf(probability, df))


@dataclass
class PairedComparison:
    system_a: str
    system_b: str
    metric: str
    users: int
    seeds: int
    mean_a: float
    mean_b: float
    difference: float
    relative: float
    t_statistic: float
    p_value: float
    clustered_se: float
    ci_low: float
    ci_high: float
    bootstrap_low: Optional[float] = None
    bootstrap_high: Optional[float] = None

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)


def difference_matrix(a: Sequence[Mapping[int, float]], b: Sequence[Mapping[int, float]]):
    """Stack per-seed per-user values into (users, seeds) arrays on the common users."""
    if len(a) != len(b) or not a:
        raise ValueError("both systems need results for the same, non-empty list of seeds")
    common = set(a[0])
    for mapping in list(a) + list(b):
        common &= set(mapping)
    users = sorted(common)
    if not users:
        raise ValueError("the two systems share no evaluated users")
    values_a = np.array([[a[s][u] for s in range(len(a))] for u in users], dtype=np.float64)
    values_b = np.array([[b[s][u] for s in range(len(b))] for u in users], dtype=np.float64)
    return users, values_a, values_b


def two_way_clustered_se(delta: np.ndarray) -> float:
    """Standard error of ``delta.mean()`` clustered by rows (users) and columns (seeds).

    V = c_u V_users + c_s V_seeds - c_us V_cells, with the usual G/(G-1) small-sample factors;
    if the combination is negative, the larger one-way variance is used instead.
    """
    users, seeds = delta.shape
    n = delta.size
    residual = delta - delta.mean()
    v_users = float((residual.sum(axis=1) ** 2).sum()) / n ** 2
    v_seeds = float((residual.sum(axis=0) ** 2).sum()) / n ** 2
    v_cells = float((residual ** 2).sum()) / n ** 2
    c_users = users / (users - 1) if users > 1 else 1.0
    c_seeds = seeds / (seeds - 1) if seeds > 1 else 1.0
    c_cells = n / (n - 1) if n > 1 else 1.0
    variance = c_users * v_users + c_seeds * v_seeds - c_cells * v_cells
    if variance <= 0:
        variance = max(c_users * v_users, c_seeds * v_seeds)
    return math.sqrt(max(variance, 0.0))


def bias_corrected_bootstrap(per_user: np.ndarray, resamples: int = 10000,
                             alpha: float = 0.05, seed: int = 0):
    rng = np.random.default_rng(seed)
    estimate = float(per_user.mean())
    count = per_user.shape[0]
    means = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, 1000):
        stop = min(resamples, start + 1000)
        index = rng.integers(0, count, size=(stop - start, count))
        means[start:stop] = per_user[index].mean(axis=1)
    below = float(np.mean(means < estimate))
    below = min(max(below, 1.0 / (resamples + 1)), 1.0 - 1.0 / (resamples + 1))
    z0 = _NORMAL.inv_cdf(below)
    low_q = _NORMAL.cdf(2 * z0 + _NORMAL.inv_cdf(alpha / 2))
    high_q = _NORMAL.cdf(2 * z0 + _NORMAL.inv_cdf(1 - alpha / 2))
    return float(np.quantile(means, low_q)), float(np.quantile(means, high_q))


def paired_comparison(name_a: str, a: Sequence[Mapping[int, float]], name_b: str,
                      b: Sequence[Mapping[int, float]], metric: str = "ndcg@10",
                      alpha: float = 0.05, bootstrap: int = 0, seed: int = 0,
                      small_sample: bool = False) -> PairedComparison:
    """Compare system A with system B.

    The confidence interval uses the normal critical value by default. ``small_sample`` uses
    Student-t with (fewest clusters - 1) degrees of freedom instead, which is more conservative
    when the number of seeds is small (it needs SciPy).
    """
    users, values_a, values_b = difference_matrix(a, b)
    delta = values_a - values_b
    per_user = delta.mean(axis=1)
    count = per_user.shape[0]
    difference = float(per_user.mean())
    sd = float(per_user.std(ddof=1)) if count > 1 else 0.0
    t_statistic = difference / (sd / math.sqrt(count)) if sd > 0 else 0.0
    p_value = _t_sf_two_sided(t_statistic, count - 1) if sd > 0 else 1.0
    se = two_way_clustered_se(delta)
    clusters = min(delta.shape)
    if small_sample and clusters > 1:
        critical = _t_quantile(1 - alpha / 2, clusters - 1)
    else:
        critical = _NORMAL.inv_cdf(1 - alpha / 2)
    mean_b = float(values_b.mean())
    comparison = PairedComparison(
        system_a=name_a, system_b=name_b, metric=metric, users=count, seeds=delta.shape[1],
        mean_a=float(values_a.mean()), mean_b=mean_b, difference=difference,
        relative=difference / mean_b if mean_b else float("nan"),
        t_statistic=t_statistic, p_value=p_value, clustered_se=se,
        ci_low=difference - critical * se, ci_high=difference + critical * se)
    if bootstrap > 0:
        comparison.bootstrap_low, comparison.bootstrap_high = bias_corrected_bootstrap(
            per_user, bootstrap, alpha, seed)
    return comparison


def seed_summary(per_seed_means: Sequence[float]) -> Dict[str, float]:
    values = np.asarray(per_seed_means, dtype=np.float64)
    return {"mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
            "seeds": int(values.size)}


def compare_runs(runs: Mapping[str, Sequence["RunResult"]], reference: str,
                 metric: str = "ndcg@10", bootstrap: int = 0,
                 small_sample: bool = False) -> List[PairedComparison]:
    """Compare every system in ``runs`` (name -> one RunResult per seed) with ``reference``."""
    if reference not in runs:
        raise KeyError(f"reference system {reference!r} not among {sorted(runs)}")
    base = [run.per_user(metric) for run in runs[reference]]
    out = []
    for name, results in runs.items():
        if name == reference:
            continue
        values = [run.per_user(metric) for run in results]
        out.append(paired_comparison(name, values, reference, base, metric,
                                     bootstrap=bootstrap, small_sample=small_sample))
    return out
