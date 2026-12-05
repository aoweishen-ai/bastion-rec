"""Most-popular items from the training split: a sanity floor for every benchmark."""
from __future__ import annotations

import numpy as np

from ..bench.protocol import Recommendation, Request


class PopularityRecommender:
    def __init__(self, popularity: np.ndarray, name: str = "Popularity"):
        self.name = name
        self.order = [int(i) for i in np.argsort(-np.asarray(popularity), kind="stable")]

    def recommend(self, request: Request, k: int) -> Recommendation:
        return Recommendation(items=self.order[:k])
