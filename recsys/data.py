"""Data loading, a synthetic generator for tests, and the chronological split."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

GENRES = [
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime", "Documentary", "Drama",
    "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller",
    "War", "Western",
]


@dataclass
class Dataset:
    """Interactions with contiguous user and item indices, sorted by (user, time)."""
    user: np.ndarray          # int32 [n]
    item: np.ndarray          # int32 [n]
    rating: np.ndarray        # float32 [n]
    ts: np.ndarray            # int64 [n]
    n_users: int
    n_items: int
    item_genres: np.ndarray   # float32 [n_items, n_genres], multi-hot
    raw_user_ids: np.ndarray  # index -> original id
    raw_item_ids: np.ndarray
    item_titles: list


def _finalise(u, i, r, t, genres_by_raw_item, titles_by_raw_item, min_user_interactions):
    """Drop light users, reindex to 0..n-1, sort by (user, time)."""
    keep = np.ones(len(u), dtype=bool)
    ids, counts = np.unique(u, return_counts=True)
    light = set(ids[counts < min_user_interactions].tolist())
    if light:
        keep = np.array([x not in light for x in u.tolist()])
    u, i, r, t = u[keep], i[keep], r[keep], t[keep]

    raw_users, u_idx = np.unique(u, return_inverse=True)
    raw_items, i_idx = np.unique(i, return_inverse=True)
    order = np.lexsort((t, u_idx))
    n_genres = len(GENRES)
    item_genres = np.zeros((len(raw_items), n_genres), dtype=np.float32)
    titles = []
    for idx, raw in enumerate(raw_items.tolist()):
        item_genres[idx] = genres_by_raw_item.get(raw, np.zeros(n_genres, dtype=np.float32))
        titles.append(titles_by_raw_item.get(raw, str(raw)))
    return Dataset(
        user=u_idx[order].astype(np.int32), item=i_idx[order].astype(np.int32),
        rating=r[order].astype(np.float32), ts=t[order].astype(np.int64),
        n_users=len(raw_users), n_items=len(raw_items), item_genres=item_genres,
        raw_user_ids=raw_users, raw_item_ids=raw_items, item_titles=titles,
    )


def load_movielens_1m(folder: str, min_rating: float = 4.0, min_user_interactions: int = 10) -> Dataset:
    """Reads ratings.dat and movies.dat from the MovieLens 1M folder.

    Ratings of min_rating and above count as positive implicit feedback.
    """
    ratings = _read_ratings(os.path.join(folder, "ratings.dat"))
    u, i, r, t = ratings
    pos = r >= min_rating
    u, i, r, t = u[pos], i[pos], r[pos], t[pos]

    genres, titles = {}, {}
    with open(os.path.join(folder, "movies.dat"), encoding="latin-1") as f:
        for line in f:
            parts = line.rstrip("\n").split("::")
            if len(parts) != 3:
                continue
            vec = np.zeros(len(GENRES), dtype=np.float32)
            for g in parts[2].split("|"):
                if g in GENRES:
                    vec[GENRES.index(g)] = 1.0
            genres[int(parts[0])] = vec
            titles[int(parts[0])] = parts[1]
    return _finalise(u, i, r.astype(np.float32), t, genres, titles, min_user_interactions)


def _read_ratings(path):
    u, i, r, t = [], [], [], []
    with open(path, encoding="latin-1") as f:
        for line in f:
            a, b, c, d = line.split("::")
            u.append(int(a)); i.append(int(b)); r.append(int(c)); t.append(int(d))
    return np.array(u), np.array(i), np.array(r), np.array(t)


def make_synthetic(n_users: int = 3000, n_items: int = 2000, dim: int = 16, seed: int = 0) -> Dataset:
    """Synthetic implicit feedback with the structure real data has.

    Items live in a latent space tied to their genres. Popularity follows a long tail.
    Each user's taste drifts over time, so recent history says more than old history.
    """
    rng = np.random.default_rng(seed)
    n_genres = len(GENRES)
    genre_vecs = rng.normal(size=(n_genres, dim))

    item_genres = np.zeros((n_items, n_genres), dtype=np.float32)
    for it in range(n_items):
        item_genres[it, rng.choice(n_genres, size=rng.integers(1, 4), replace=False)] = 1.0
    item_vecs = item_genres @ genre_vecs / item_genres.sum(1, keepdims=True) + 0.6 * rng.normal(size=(n_items, dim))
    item_vecs /= np.linalg.norm(item_vecs, axis=1, keepdims=True)
    pop_bias = -0.9 * np.log(rng.permutation(n_items) + 1.0)

    users, items, ratings, times = [], [], [], []
    for uid in range(n_users):
        start = rng.normal(size=dim); start /= np.linalg.norm(start)
        end = start + 0.9 * rng.normal(size=dim); end /= np.linalg.norm(end)
        n = int(np.clip(rng.lognormal(3.6, 0.6), 15, 300))
        available = np.ones(n_items, dtype=bool)
        t0 = int(rng.integers(0, 10**6))
        for step in range(n):
            frac = step / max(n - 1, 1)
            taste = (1 - frac) * start + frac * end
            logits = 6.0 * (item_vecs @ taste) + pop_bias
            logits[~available] = -np.inf
            p = np.exp(logits - logits.max()); p /= p.sum()
            it = int(rng.choice(n_items, p=p))
            available[it] = False
            users.append(uid); items.append(it); times.append(t0 + step)
            ratings.append(float(np.clip(round(4.2 + 0.8 * rng.normal()), 4, 5)))

    genres = {i: item_genres[i] for i in range(n_items)}
    titles = {i: f"item-{i}" for i in range(n_items)}
    return _finalise(np.array(users), np.array(items), np.array(ratings, dtype=np.float32),
                     np.array(times), genres, titles, min_user_interactions=10)


def chronological_split(ds: Dataset, base_frac: float = 0.7, val_frac: float = 0.15):
    """Splits each user's history by time. Returns three boolean masks: base, val, test.

    Oldest 70% trains the retrieval model, the next 15% labels the ranker,
    the newest 15% is the test set. Nothing from the future leaks into training.
    """
    n = len(ds.user)
    starts = np.flatnonzero(np.r_[True, ds.user[1:] != ds.user[:-1]])
    ends = np.r_[starts[1:], n]
    part = np.zeros(n, dtype=np.int8)
    for s, e in zip(starts, ends):
        m = e - s
        b = s + max(int(m * base_frac), 1)
        v = min(b + max(int(m * val_frac), 1), e - 1)
        part[b:v] = 1
        part[v:e] = 2
    return part == 0, part == 1, part == 2
