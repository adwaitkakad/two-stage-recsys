"""Train, evaluate and save the two-stage recommender.

    python -m recsys.pipeline --data data/ml-1m        # MovieLens 1M
    python -m recsys.pipeline --synthetic               # no download needed
    python -m recsys.pipeline --data data/ml-1m --retrieval two_tower --out artifacts_tt
"""
from __future__ import annotations

import argparse
import json
import os
import time

import joblib
import numpy as np
from scipy import sparse
from sklearn.ensemble import HistGradientBoostingClassifier

from .als import fit_als
from .data import chronological_split, load_movielens_1m, make_synthetic
from .features import FEATURE_NAMES, build_features, build_store
from .metrics import hit_rate_at_k, ndcg_at_k, recall_at_k
from .recommender import Recommender, retrieve_exact


def _matrix(ds, mask):
    return sparse.csr_matrix((np.ones(mask.sum(), dtype=np.float32), (ds.user[mask], ds.item[mask])),
                             shape=(ds.n_users, ds.n_items))


def _store(ds, mask, U, V):
    return build_store(ds.user[mask], ds.item[mask], ds.rating[mask], ds.n_users, ds.n_items,
                       ds.item_genres, U, V)


def _relevant(ds, mask):
    rel = [set() for _ in range(ds.n_users)]
    for u, i in zip(ds.user[mask].tolist(), ds.item[mask].tolist()):
        rel[u].add(i)
    return rel


def _evaluate(name, recommend_fn, relevant, users, k=10):
    r = n = h = 0.0
    for u in users:
        ranked = recommend_fn(u).tolist()
        r += recall_at_k(ranked, relevant[u], k)
        n += ndcg_at_k(ranked, relevant[u], k)
        h += hit_rate_at_k(ranked, relevant[u], k)
    m = len(users)
    out = {"model": name, f"recall@{k}": r / m, f"ndcg@{k}": n / m, f"hit_rate@{k}": h / m}
    print(f"{name:34s} recall@{k}={out[f'recall@{k}']:.4f} ndcg@{k}={out[f'ndcg@{k}']:.4f} "
          f"hit@{k}={out[f'hit_rate@{k}']:.4f}")
    return out


ALS_GRID = [  # (factors, alpha, reg)
    (16, 2.0, 1.0), (32, 2.0, 1.0), (32, 5.0, 0.1), (64, 5.0, 0.1),
    (64, 10.0, 0.5), (64, 20.0, 0.05), (128, 10.0, 0.5), (128, 40.0, 0.05),
]


def tune_als(ds, base, val, iters=8, seed=0):
    """Picks ALS settings by NDCG@10 on the validation period. The test period is never touched."""
    R = _matrix(ds, base)
    rel = _relevant(ds, val)
    users = [u for u in range(ds.n_users) if rel[u]]
    best, best_score = None, -1.0
    for factors, alpha, reg in ALS_GRID:
        U, V = fit_als(R, factors=factors, alpha=alpha, reg=reg, iters=iters, seed=seed)
        store = _store(ds, base, U, V)
        score = float(np.mean([ndcg_at_k(retrieve_exact(store, u, 10).tolist(), rel[u], 10) for u in users]))
        print(f"  tune factors={factors:<4d} alpha={alpha:<5} reg={reg:<5} val ndcg@10={score:.4f}")
        if score > best_score:
            best, best_score = {"factors": factors, "alpha": alpha, "reg": reg}, score
    print(f"  chosen {best}")
    return best


def run(ds, out_dir="artifacts", als_params=None, als_iters=12, n_candidates=200, seed=0,
        retrieval="als", epochs=15):
    """retrieval is "als" (NumPy) or "two_tower" (PyTorch). Everything after stage 1 is identical."""
    t_start = time.time()
    base, val, test = chronological_split(ds)
    print(f"users={ds.n_users} items={ds.n_items} interactions={len(ds.user)} "
          f"(base={base.sum()} val={val.sum()} test={test.sum()})")
    if retrieval == "two_tower":
        from .two_tower import fit_two_tower  # imported here so ALS runs without PyTorch installed
        label = "Two tower"
        params = {"factors": 64, "epochs": epochs}

        def fit(mask):
            return fit_two_tower(_matrix(ds, mask), ds.item_genres, seed=seed, **params)
    else:
        label = "ALS"
        params = als_params if als_params is not None else tune_als(ds, base, val, seed=seed)

        def fit(mask):
            return fit_als(_matrix(ds, mask), iters=als_iters, seed=seed, **params)

    # Stage 1 model for ranker training: sees only the oldest 70%.
    U_a, V_a = fit(base)
    store_a = _store(ds, base, U_a, V_a)

    # Ranker training set: candidates from stage 1, labelled by what the user did next (val).
    val_rel = _relevant(ds, val)
    X, y = [], []
    for u in range(ds.n_users):
        if not val_rel[u]:
            continue
        cands = retrieve_exact(store_a, u, n_candidates)
        X.append(build_features(store_a, u, cands))
        y.append(np.fromiter((c in val_rel[u] for c in cands.tolist()), dtype=np.int8, count=len(cands)))
    X, y = np.vstack(X), np.concatenate(y)
    print(f"ranker training rows={len(y)} positive rate={y.mean():.4f}")
    ranker = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                            l2_regularization=1.0, random_state=seed)
    ranker.fit(X, y)

    # Final stage 1 model: base + val. The test period stays unseen by everything.
    train = base | val
    U_b, V_b = fit(train)
    store = _store(ds, train, U_b, V_b)

    test_rel = _relevant(ds, test)
    users = [u for u in range(ds.n_users) if test_rel[u]]
    exact = Recommender(store, ranker, n_candidates, use_ann=False)
    served = Recommender(store, ranker, n_candidates, use_ann=True)

    def popularity(u):
        p = store.popular[: 10 + len(store.seen[u])]
        return p[~np.isin(p, store.seen[u])][:10]

    results = [
        _evaluate("popularity baseline", popularity, test_rel, users),
        _evaluate(f"{label} retrieval only", lambda u: exact.retrieve(u)[:10], test_rel, users),
        _evaluate(f"{label} + GBDT ranker (exact search)", lambda u: exact.recommend(u, 10), test_rel, users),
        _evaluate(f"{label} + GBDT ranker (HNSW, served)", lambda u: served.recommend(u, 10), test_rel, users),
    ]
    ceiling = float(np.mean([recall_at_k(exact.retrieve(u).tolist(), test_rel[u], n_candidates) for u in users]))
    print(f"retrieval recall@{n_candidates} (ranker ceiling) = {ceiling:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    joblib.dump({"store": store, "ranker": ranker, "n_candidates": n_candidates,
                 "raw_user_ids": ds.raw_user_ids, "raw_item_ids": ds.raw_item_ids,
                 "item_titles": ds.item_titles}, os.path.join(out_dir, "model.joblib"), compress=3)
    report = {
        "dataset": {"users": ds.n_users, "items": ds.n_items, "interactions": int(len(ds.user)),
                    "test_users": len(users)},
        "results": results,
        f"retrieval_recall@{n_candidates}": ceiling,
        "retrieval": label,
        "retrieval_params": params,
        "feature_names": FEATURE_NAMES,
        "train_seconds": round(time.time() - t_start, 1),
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="folder with MovieLens 1M ratings.dat and movies.dat")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--retrieval", choices=["als", "two_tower"], default="als")
    ap.add_argument("--epochs", type=int, default=15, help="two tower training epochs")
    ap.add_argument("--no-tune", action="store_true", help="skip the ALS grid search")
    args = ap.parse_args()
    if args.synthetic or not args.data:
        ds = make_synthetic()
        name = "synthetic"
    else:
        ds = load_movielens_1m(args.data)
        name = "movielens-1m"
    fixed = {"factors": 64, "alpha": 10.0, "reg": 0.5} if args.no_tune else None
    report = run(ds, args.out, als_params=fixed, als_iters=args.iters,
                 retrieval=args.retrieval, epochs=args.epochs)
    report["dataset"]["name"] = name
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
