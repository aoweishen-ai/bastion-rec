"""Benchmark your own recommender with the BASTION protocol.

Run from the repository root:

    python examples/benchmark_your_model.py --splits splits/synthetic

where the splits were exported with ``bastion-bench prepare --dataset synthetic --output
splits/synthetic`` (or any other dataset). The example implements a tiny item-to-item
co-occurrence model; replace ``CooccurrenceRecommender`` with your own model. Anything with a
``name`` attribute and a ``recommend(request, k)`` method works.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict

from bastion.baselines import PopularityRecommender
from bastion.bench import Recommendation, Request, load_splits, run
from bastion.bench.protocol import as_requests, targets_of
from bastion.bench.report import summary_table


class CooccurrenceRecommender:
    """Recommends the items that most often follow the user's last item in training data."""

    name = "Co-occurrence"

    def __init__(self, dataset):
        self.next_items = defaultdict(Counter)
        popularity = Counter()
        for history in dataset.train:
            popularity.update(history)
            for current, following in zip(history, history[1:]):
                self.next_items[current][following] += 1
        self.fallback = [item for item, _ in popularity.most_common()]

    def recommend(self, request: Request, k: int) -> Recommendation:
        ranked = [item for item, _ in self.next_items[request.history[-1]].most_common(k)] \
            if request.history else []
        for item in self.fallback:
            if len(ranked) >= k:
                break
            if item not in ranked:
                ranked.append(item)
        return Recommendation(items=ranked[:k])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", required=True)
    parser.add_argument("--output", default="runs/examples")
    args = parser.parse_args()

    dataset = load_splits(args.splits)
    rows = dataset.test_requests()
    requests, targets = as_requests(rows), targets_of(rows)
    results = []
    for model in (PopularityRecommender(dataset.item_popularity),
                  CooccurrenceRecommender(dataset)):
        result = run(model, requests, targets)
        result.save(args.output)          # per-request records for `bastion-bench compare`
        results.append(result)
    print(summary_table(results))


if __name__ == "__main__":
    main()
