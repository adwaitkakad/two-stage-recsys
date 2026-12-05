import asyncio
import json
import os
import sys

import numpy as np
import pytest
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recsys.als import fit_als, implicit_loss  # noqa: E402
from recsys.ann import HNSWIndex, MipsIndex  # noqa: E402
from recsys.data import chronological_split, make_synthetic  # noqa: E402
from recsys.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k  # noqa: E402


def test_metrics_known_values():
    assert recall_at_k([1, 2, 3], {1, 9}, 3) == 0.5
    assert hit_rate_at_k([1, 2, 3], {7}, 3) == 0.0
    assert ndcg_at_k([1, 2], {1, 2}, 2) == pytest.approx(1.0)
    assert ndcg_at_k([5, 1], {1}, 2) == pytest.approx(1 / np.log2(3))
    assert ndcg_at_k([1], set(), 1) == 0.0


def test_hnsw_matches_brute_force():
    rng = np.random.default_rng(1)
    data = rng.normal(size=(5000, 32)).astype(np.float32)
    queries = rng.normal(size=(200, 32)).astype(np.float32)
    index = HNSWIndex(32, max_elements=5000)
    index.add(data)
    assert len(index) == 5000
    labels, dists = index.search(queries, 10, ef=200)
    d2 = ((queries[:, None, :] - data[None, :, :]) ** 2).sum(-1)
    truth = np.argsort(d2, axis=1)[:, :10]
    recall = np.mean([len(set(labels[i]) & set(truth[i])) / 10 for i in range(200)])
    assert recall > 0.95
    assert np.all(np.diff(dists, axis=1) >= 0)  # results come back sorted


def test_hnsw_small_index_and_exact_hit():
    data = np.eye(4, dtype=np.float32)
    index = HNSWIndex(4, max_elements=4)
    index.add(data, labels=np.array([10, 11, 12, 13]))
    labels, dists = index.search(data[2], 10)  # ask for more than exist
    assert labels[0, 0] == 12 and dists[0, 0] == 0.0
    assert set(labels[0, :4]) == {10, 11, 12, 13} and np.all(labels[0, 4:] == -1)


def test_mips_finds_largest_inner_product():
    rng = np.random.default_rng(2)
    items = rng.normal(size=(3000, 24)).astype(np.float32) * rng.uniform(0.2, 3.0, size=(3000, 1)).astype(np.float32)
    queries = rng.normal(size=(100, 24)).astype(np.float32)
    got = MipsIndex(items).search(queries, 10, ef=300)
    truth = np.argsort(-(queries @ items.T), axis=1)[:, :10]
    assert np.mean([len(set(got[i]) & set(truth[i])) / 10 for i in range(100)]) > 0.95


def test_als_loss_goes_down():
    rng = np.random.default_rng(3)
    R = sparse.csr_matrix((rng.random((60, 40)) < 0.15).astype(np.float32))
    losses = []
    for iters in (1, 3, 8):
        U, V = fit_als(R, factors=8, reg=0.1, alpha=10.0, iters=iters, seed=0)
        losses.append(implicit_loss(R, U, V, 0.1, 10.0))
    assert losses[0] > losses[1] > losses[2]


def test_split_is_chronological_and_complete():
    ds = make_synthetic(n_users=50, n_items=200, seed=4)
    base, val, test = chronological_split(ds)
    assert np.all(base.astype(int) + val.astype(int) + test.astype(int) == 1)
    for u in range(ds.n_users):
        m = ds.user == u
        assert ds.ts[m & base].max() <= ds.ts[m & test].min()
        assert test[m].sum() >= 1 and base[m].sum() >= 1


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    from recsys import pipeline, serve
    out = tmp_path_factory.mktemp("artifacts")
    ds = make_synthetic(n_users=300, n_items=400, seed=5)
    report = pipeline.run(ds, str(out), als_params={"factors": 16, "alpha": 2.0, "reg": 1.0}, als_iters=5)
    return serve.Service(str(out / "model.joblib")), report


def test_pipeline_ranker_beats_retrieval_alone(service):
    _, report = service
    by_name = {r["model"]: r["ndcg@10"] for r in report["results"]}
    assert by_name["ALS + GBDT ranker (exact search)"] > by_name["ALS retrieval only"]


def test_recommendations_exclude_seen_items(service):
    svc, _ = service
    rec = svc.recommender
    for u in range(50):
        items = rec.recommend(u, 10)
        assert len(items) == 10 and len(set(items.tolist())) == 10
        assert not set(items.tolist()) & set(rec.store.seen[u].tolist())


def test_api_routes(service):
    from recsys import serve
    svc, _ = service
    status, _, body = serve.handle(svc, "/recommend", "user_id=3&k=5")
    assert status == 200 and len(json.loads(body)["items"]) == 5 and json.loads(body)["source"] == "two_stage"
    status, _, body = serve.handle(svc, "/recommend", "user_id=99999999")
    assert status == 200 and json.loads(body)["source"] == "popularity_fallback"
    assert serve.handle(svc, "/recommend", "k=5")[0] == 400
    assert serve.handle(svc, "/recommend", "user_id=1&k=1000")[0] == 400
    assert serve.handle(svc, "/nope", "")[0] == 404
    assert serve.handle(svc, "/healthz", "")[0] == 200


def test_asgi_app_end_to_end(service, monkeypatch):
    from recsys import serve
    svc, _ = service
    monkeypatch.setattr(serve, "_service", svc)
    sent = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "path": "/recommend", "query_string": b"user_id=1&k=3"}
    asyncio.run(serve.app(scope, receive, send))
    assert sent[0]["status"] == 200 and len(json.loads(sent[1]["body"])["items"]) == 3
    assert 'recsys_requests_total{path="/recommend",status="200"}' in svc.metrics.render()


def test_fastapi_app(service, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from recsys import api, serve
    svc, _ = service
    monkeypatch.setattr(serve, "_service", svc)
    with TestClient(api.app) as client:
        r = client.get("/recommend", params={"user_id": 3, "k": 5})
        assert r.status_code == 200 and len(r.json()["items"]) == 5 and r.json()["source"] == "two_stage"
        assert client.get("/recommend", params={"user_id": 99999999}).json()["source"] == "popularity_fallback"
        assert client.get("/recommend", params={"user_id": 1, "k": 1000}).status_code == 422
        assert client.get("/recommend").status_code == 422
        assert client.get("/healthz").json()["status"] == "ok"
        assert "recsys_requests_total" in client.get("/metrics").text


def test_two_tower_learns_and_plugs_into_pipeline(tmp_path):
    pytest.importorskip("torch")
    from recsys import pipeline
    from recsys.two_tower import fit_two_tower
    ds = make_synthetic(n_users=300, n_items=400, seed=6)
    R = sparse.csr_matrix((np.ones(len(ds.user), dtype=np.float32), (ds.user, ds.item)),
                          shape=(ds.n_users, ds.n_items))
    U, V = fit_two_tower(R, ds.item_genres, factors=16, hidden=32, epochs=8, batch_size=512, verbose=False)
    assert U.shape == (ds.n_users, 16) and V.shape == (ds.n_items, 16)
    assert np.allclose(np.linalg.norm(U, axis=1), 1.0, atol=1e-4)
    # Items a user interacted with should score higher than random items.
    scores = U @ V.T
    assert scores[ds.user, ds.item].mean() > scores.mean() + 0.02
    report = pipeline.run(ds, str(tmp_path), retrieval="two_tower", epochs=5)
    assert report["retrieval"] == "Two tower" and len(report["results"]) == 4
