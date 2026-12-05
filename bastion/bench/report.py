"""Markdown and JSON reports for benchmark results."""
from __future__ import annotations

import json
import math
import os
from typing import Iterable, Mapping, Sequence

from .frontier import OperatingPoint
from .runner import RunResult
from .stats import PairedComparison, seed_summary

SUMMARY_COLUMNS = [
    ("recall@5", "R@5", "{:.4f}"), ("ndcg@5", "N@5", "{:.4f}"),
    ("recall@10", "R@10", "{:.4f}"), ("ndcg@10", "N@10", "{:.4f}"),
    ("latency_mean_ms", "mean ms", "{:.3g}"), ("latency_p50_ms", "P50 ms", "{:.3g}"),
    ("latency_p99_ms", "P99 ms", "{:.3g}"), ("mean_tokens", "tokens", "{:.1f}"),
    ("mean_nominal_cost_ms", "nominal ms", "{:.2f}"), ("meta_gflops", "GFLOPs", "{:.2f}"),
]


def _fmt(value, pattern: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return pattern.format(value)


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def summary_table(results: Sequence[RunResult]) -> str:
    columns = [column for column in SUMMARY_COLUMNS
               if any(column[0] in result.summary() for result in results)]
    rows = []
    for result in results:
        summary = result.summary()
        rows.append([result.name] + [_fmt(summary.get(key), pattern)
                                     for key, _, pattern in columns])
    return markdown_table(["system"] + [label for _, label, _ in columns], rows)


def multi_seed_table(runs: Mapping[str, Sequence[RunResult]],
                     metrics: Sequence[str] = ("ndcg@10", "recall@10")) -> str:
    rows = []
    for name, results in runs.items():
        row = [name, str(len(results))]
        for metric in metrics:
            stats = seed_summary([result.metrics[metric] for result in results])
            row.append(f"{stats['mean']:.4f} ± {stats['std']:.4f}" if stats["seeds"] > 1
                       else f"{stats['mean']:.4f}")
        latency = [result.cost.get("latency_mean_ms") for result in results]
        latency = [value for value in latency if value is not None]
        row.append(f"{sum(latency) / len(latency):.2f}" if latency else "–")
        rows.append(row)
    return markdown_table(["system", "seeds"] + [f"{m} (mean ± std)" for m in metrics]
                          + ["mean ms"], rows)


def comparison_table(comparisons: Sequence[PairedComparison]) -> str:
    rows = []
    for item in comparisons:
        boot = (f"[{item.bootstrap_low:+.4f}, {item.bootstrap_high:+.4f}]"
                if item.bootstrap_low is not None else "–")
        rows.append([f"{item.system_a} vs {item.system_b}", str(item.users), str(item.seeds),
                     f"{item.difference:+.4f}", f"{100 * item.relative:+.1f}%",
                     f"[{item.ci_low:+.4f}, {item.ci_high:+.4f}]", boot,
                     f"{item.p_value:.3g}"])
    return markdown_table(["comparison", "users", "seeds", f"Δ {comparisons[0].metric if comparisons else ''}",
                           "relative", "95% CI (clustered)", "95% CI (bootstrap)", "p (paired t)"],
                          rows)


def frontier_markdown(frontiers: Mapping[str, Sequence[OperatingPoint]]) -> str:
    rows = []
    for name, points in frontiers.items():
        for point in sorted(points, key=lambda p: p.cost):
            extra = point.extra or {}
            rows.append([name, point.knob, f"{point.cost:.2f}",
                         _fmt(extra.get("latency_p50_ms"), "{:.2f}"),
                         _fmt(extra.get("latency_p99_ms"), "{:.2f}"),
                         _fmt(extra.get("nominal_cost_ms"), "{:.2f}"), f"{point.quality:.4f}"])
    return markdown_table(["system", "knob", "mean ms", "P50 ms", "P99 ms", "nominal ms",
                           "NDCG@10"], rows)


def write_json(payload, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
    return path


def write_text(text: str, path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.rstrip() + "\n")
    return path
