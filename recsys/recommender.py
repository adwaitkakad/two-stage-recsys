"""The two stages: retrieve candidates, then rank them."""
from __future__ import annotations

import numpy as np

from .ann import MipsIndex
from .features import FeatureStore, build_features


def retrieve_exact(store: FeatureStore, u: int, n: int) -> np.ndarray:
    """Brute force top-n by inner product, unseen items only. Used as ground truth."""
    scores = store.item_factors @ store.user_factors[u]
    scores[store.seen[u]] = -np.inf
    top = np.argpartition(-scores, min(n, len(scores) - 1))[:n]
    return top[np.argsort(-scores[top])].astype(np.int32)


class Recommender:
    def __init__(self, store: FeatureStore, ranker=None, n_candidates: int = 200, ef: int = 256,
                 use_ann: bool = True):
        self.store = store
        self.ranker = ranker
        self.n_candidates = n_candidates
        self.ef = ef
        self.index = MipsIndex(store.item_factors) if use_ann else None

    def retrieve(self, u: int) -> np.ndarray:
        if self.index is None:
            return retrieve_exact(self.store, u, self.n_candidates)
        seen = self.store.seen[u]
        # Ask for extra neighbours because items the user already saw get filtered out.
        k = min(self.n_candidates + len(seen), len(self.store.item_factors))
        got = self.index.search(self.store.user_factors[u], k, max(self.ef, k))[0]
        got = got[got >= 0]
        return got[~np.isin(got, seen)][: self.n_candidates]

    def recommend(self, u: int, k: int = 10) -> np.ndarray:
        cands = self.retrieve(u)
        if self.ranker is None or len(cands) == 0:
            return cands[:k]
        scores = self.ranker.predict_proba(build_features(self.store, u, cands))[:, 1]
        return cands[np.argsort(-scores, kind="stable")[:k]]

    def popular(self, k: int = 10) -> np.ndarray:
        """Fallback for users the model has never seen."""
        return self.store.popular[:k]
