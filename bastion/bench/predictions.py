"""Score ranked lists produced by any other code against the benchmark targets.

Input is JSON Lines, one request per line::

    {"user": 17, "items": [523, 88, 1024, ...], "latency_ms": 3.1}

``user`` and ``items`` are indices from the exported splits (``--id-space index``) or the
original identifiers from users.tsv / items.tsv (``--id-space original``). ``latency_ms`` is
optional; when present it is summarised like the built-in runner's measurements.
"""
from __future__ import annotations

import json
from typing import Dict, List, Sequence

from ..data.dataset import SequentialDataset
from ..evaluation.metrics import rank_of
from .runner import RunResult, metrics_from_rank


def score_predictions(path: str, dataset: SequentialDataset, name: str,
                      split: str = "test", id_space: str = "index",
                      cutoffs: Sequence[int] = (5, 10), allow_missing: bool = False) -> RunResult:
    if split not in {"test", "valid"}:
        raise ValueError("split must be test or valid")
    if id_space not in {"index", "original"}:
        raise ValueError("id_space must be index or original")
    targets = dataset.test_target if split == "test" else dataset.valid_target
    user_index: Dict[str, int] = {u: i for i, u in enumerate(dataset.user_ids)}
    item_index: Dict[str, int] = {item: i for i, item in enumerate(dataset.item_ids)}
    k = max(cutoffs)
    seen: Dict[int, dict] = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if id_space == "original":
                user = user_index.get(str(row["user"]))
                items = [item_index.get(str(item), -1) for item in row["items"]]
            else:
                user = int(row["user"])
                items = [int(item) for item in row["items"]]
            if user is None or not 0 <= user < len(targets):
                raise ValueError(f"line {line_number}: unknown user {row['user']!r}")
            if user in seen:
                raise ValueError(f"line {line_number}: user {row['user']!r} appears twice")
            if len(set(items[:k])) != len(items[:k]):
                raise ValueError(f"line {line_number}: duplicate items in the top {k}")
            seen[user] = {"items": items[:k], "latency_ms": row.get("latency_ms")}
    result = RunResult(name=name, cutoffs=tuple(cutoffs), meta={"source": path, "split": split})
    missing: List[int] = []
    for user, target in enumerate(targets):
        if target < 0:
            continue
        if user not in seen:
            missing.append(user)
            if not allow_missing:
                continue
            entry = {"items": [], "latency_ms": None}
        else:
            entry = seen[user]
        rank = rank_of(entry["items"], target)
        record = {"user": user, "target": int(target), "rank": rank,
                  "history_length": len(dataset.train[user])}
        record.update(metrics_from_rank(rank, cutoffs))
        if entry["latency_ms"] is not None:
            record["latency_ms"] = float(entry["latency_ms"])
        result.records.append(record)
    if missing and not allow_missing:
        raise ValueError(f"{len(missing)} users have no prediction (e.g. {missing[:5]}); "
                         "pass allow_missing=True to count them as misses")
    result.meta["missing_users"] = len(missing)
    return result
