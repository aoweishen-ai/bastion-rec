"""A model-agnostic benchmark for sequential and generative recommendation under a compute
budget: shared splits, full-catalogue metrics, latency at batch size 1, accuracy-versus-latency
frontiers, budget-aligned gains, and paired significance tests across seeds."""
from .frontier import OperatingPoint, budget_aligned_gain, interpolate, pareto_front
from .predictions import score_predictions
from .protocol import FunctionRecommender, Recommendation, Recommender, Request
from .runner import RunResult, run
from .splits import export_splits, load_splits
from .stats import PairedComparison, compare_runs, paired_comparison

__all__ = [
    "Recommender", "Recommendation", "Request", "FunctionRecommender",
    "run", "RunResult",
    "export_splits", "load_splits", "score_predictions",
    "OperatingPoint", "pareto_front", "interpolate", "budget_aligned_gain",
    "paired_comparison", "compare_runs", "PairedComparison",
]
