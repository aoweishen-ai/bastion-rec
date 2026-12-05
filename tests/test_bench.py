import json
import math

import numpy as np
import pytest

from bastion.bench import (FunctionRecommender, OperatingPoint, Request, RunResult,
                           budget_aligned_gain, export_splits, interpolate, load_splits,
                           pareto_front, paired_comparison, run, score_predictions)
from bastion.bench.runner import metrics_from_rank
from bastion.bench.stats import two_way_clustered_se
from bastion.data.dataset import make_synthetic


def test_single_target_metrics():
    metrics = metrics_from_rank(3, (5, 10))
    assert metrics["recall@5"] == 1.0
    assert math.isclose(metrics["ndcg@10"], 1 / math.log2(4))
    assert math.isclose(metrics["mrr@10"], 1 / 3)
    assert metrics_from_rank(0, (10,))["ndcg@10"] == 0.0
    assert metrics_from_rank(11, (10,))["recall@10"] == 0.0
    for rank in range(1, 11):
        m = metrics_from_rank(rank, (10,))
        assert m["mrr@10"] <= m["ndcg@10"] <= m["recall@10"]


def test_runner_and_result_round_trip(tmp_path):
    requests = [Request(user=u, history=(u, u + 1)) for u in range(5)]
    targets = [2, 3, 4, 99, 6]
    model = FunctionRecommender("next", lambda history, k: [history[-1] + 1] + list(range(50, 50 + k - 1)))
    result = run(model, requests, targets, warmup=1)
    assert result.metrics["recall@10"] == pytest.approx(0.8)
    path = result.save(str(tmp_path))
    loaded = RunResult.load(path)
    assert loaded.metrics == result.metrics
    assert loaded.per_user() == result.per_user()


def test_runner_rejects_duplicates():
    model = FunctionRecommender("dup", lambda history, k: [1, 1, 2])
    with pytest.raises(ValueError):
        run(model, [Request(0, (5,))], [1], warmup=0)


def test_splits_round_trip_and_checksums(tmp_path):
    dataset = make_synthetic(num_users=30, num_items=40, seed=3)
    export_splits(dataset, str(tmp_path))
    loaded = load_splits(str(tmp_path))
    assert loaded.train == dataset.train
    assert loaded.test_target == dataset.test_target
    assert loaded.valid_target == dataset.valid_target
    assert loaded.item_ids == dataset.item_ids
    assert loaded.test_requests() == dataset.test_requests()
    with open(tmp_path / "test.tsv", "a", encoding="utf-8") as handle:
        handle.write("0\t1\n")
    with pytest.raises(ValueError):
        load_splits(str(tmp_path))


def test_score_external_predictions(tmp_path):
    dataset = make_synthetic(num_users=20, num_items=30, seed=4)
    path = tmp_path / "preds.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for user, target in enumerate(dataset.test_target):
            items = [target] + [i for i in range(10) if i != target][:9]
            handle.write(json.dumps({"user": dataset.user_ids[user],
                                     "items": [dataset.item_ids[i] for i in items],
                                     "latency_ms": 1.5}) + "\n")
    result = score_predictions(str(path), dataset, "oracle", id_space="original")
    assert result.metrics["ndcg@10"] == 1.0
    assert result.cost["latency_mean_ms"] == 1.5
    lines = path.read_text().splitlines()[:-1]
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError):
        score_predictions(str(path), dataset, "oracle", id_space="original")
    partial = score_predictions(str(path), dataset, "oracle", id_space="original",
                                allow_missing=True)
    assert partial.meta["missing_users"] == 1


def test_frontier_interpolation_and_bag():
    ours = [OperatingPoint("a", "1", 10, 0.04), OperatingPoint("a", "2", 20, 0.05)]
    ref = {"b": [OperatingPoint("b", "1", 5, 0.02), OperatingPoint("b", "2", 15, 0.03)]}
    assert interpolate(ours, 15) == pytest.approx(0.045)
    assert interpolate(ours, 25) is None            # no extrapolation
    assert budget_aligned_gain(ours, ref, 12) == pytest.approx(0.042 - 0.027)
    assert budget_aligned_gain(ours, ref, 18) is None
    front = pareto_front(ours + ref["b"] + [OperatingPoint("c", "x", 30, 0.01)])
    assert [p.cost for p in front] == [5, 10, 20]        # (15, 0.03) is dominated


def test_clustered_se_reduces_to_classic_se_with_one_seed():
    rng = np.random.default_rng(0)
    delta = rng.normal(size=(500, 1))
    classic = delta[:, 0].std(ddof=1) / math.sqrt(500)
    assert two_way_clustered_se(delta) == pytest.approx(classic, rel=1e-6)


def test_paired_comparison():
    rng = np.random.default_rng(1)
    users = range(400)
    base = [{u: float(rng.random() < 0.3) for u in users} for _ in range(3)]
    better = [{u: min(1.0, v + 0.05) for u, v in seed.items()} for seed in base]
    result = paired_comparison("better", better, "base", base, bootstrap=2000)
    assert result.difference > 0 and result.p_value < 1e-6
    assert result.ci_low <= result.difference <= result.ci_high
    assert result.bootstrap_low <= result.difference <= result.bootstrap_high
    same = paired_comparison("base", base, "base", base)
    assert same.difference == 0 and same.p_value == 1.0
