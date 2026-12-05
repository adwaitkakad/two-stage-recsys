"""Ranking features. The same code builds features offline (training) and online (serving),
so there is no training/serving skew."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURE_NAMES = [
    "retrieval_score", "retrieval_rank", "item_pop_log", "item_mean_rating",
    "user_count_log", "user_mean_rating", "genre_affinity", "recent_similarity",
]
RECENT_N = 5


@dataclass
class FeatureStore:
    """Everything the ranker needs, precomputed from the interaction history."""
    user_factors: np.ndarray      # [n_users, k]
    item_factors: np.ndarray      # [n_items, k]
    item_unit: np.ndarray         # item factors scaled to length 1
    item_pop_log: np.ndarray
    item_mean_rating: np.ndarray
    user_count_log: np.ndarray
    user_mean_rating: np.ndarray
    user_genre_profile: np.ndarray  # [n_users, n_genres], rows sum to 1
    item_genres: np.ndarray         # [n_items, n_genres], rows sum to 1
    user_recent: np.ndarray         # [n_users, k] unit centroid of the last RECENT_N items
    seen: list                      # per user, np.ndarray of item ids already interacted with
    popular: np.ndarray             # item ids sorted by popularity, most popular first


def build_store(user, item, rating, n_users, n_items, item_genres, user_factors, item_factors) -> FeatureStore:
    """`user`, `item`, `rating` must be sorted by (user, time)."""
    item_cnt = np.bincount(item, minlength=n_items).astype(np.float64)
    item_sum = np.bincount(item, weights=rating, minlength=n_items)
    user_cnt = np.bincount(user, minlength=n_users).astype(np.float64)
    user_sum = np.bincount(user, weights=rating, minlength=n_users)
    global_mean = float(rating.mean())

    g = item_genres / np.maximum(item_genres.sum(axis=1, keepdims=True), 1.0)
    profile = np.zeros((n_users, item_genres.shape[1]), dtype=np.float64)
    np.add.at(profile, user, g[item])
    profile /= np.maximum(profile.sum(axis=1, keepdims=True), 1e-9)

    unit = item_factors / np.maximum(np.linalg.norm(item_factors, axis=1, keepdims=True), 1e-9)
    recent = np.zeros((n_users, item_factors.shape[1]), dtype=np.float32)
    seen = [np.empty(0, dtype=np.int32)] * n_users
    starts = np.flatnonzero(np.r_[True, user[1:] != user[:-1]])
    ends = np.r_[starts[1:], len(user)]
    for s, e in zip(starts, ends):
        u = user[s]
        seen[u] = item[s:e].copy()
        c = unit[item[max(s, e - RECENT_N):e]].mean(axis=0)
        recent[u] = c / max(np.linalg.norm(c), 1e-9)

    return FeatureStore(
        user_factors=user_factors, item_factors=item_factors, item_unit=unit.astype(np.float32),
        item_pop_log=np.log1p(item_cnt).astype(np.float32),
        item_mean_rating=np.where(item_cnt > 0, item_sum / np.maximum(item_cnt, 1), global_mean).astype(np.float32),
        user_count_log=np.log1p(user_cnt).astype(np.float32),
        user_mean_rating=np.where(user_cnt > 0, user_sum / np.maximum(user_cnt, 1), global_mean).astype(np.float32),
        user_genre_profile=profile.astype(np.float32), item_genres=g.astype(np.float32),
        user_recent=recent, seen=seen, popular=np.argsort(-item_cnt).astype(np.int32),
    )


def build_features(store: FeatureStore, u: int, candidates: np.ndarray) -> np.ndarray:
    """One row per candidate, columns in FEATURE_NAMES order. Candidates arrive in retrieval order."""
    n = len(candidates)
    x = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)
    x[:, 0] = store.item_factors[candidates] @ store.user_factors[u]
    x[:, 1] = np.arange(n)
    x[:, 2] = store.item_pop_log[candidates]
    x[:, 3] = store.item_mean_rating[candidates]
    x[:, 4] = store.user_count_log[u]
    x[:, 5] = store.user_mean_rating[u]
    x[:, 6] = store.item_genres[candidates] @ store.user_genre_profile[u]
    x[:, 7] = store.item_unit[candidates] @ store.user_recent[u]
    return x
