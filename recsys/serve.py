"""HTTP serving. A plain ASGI app, so the only runtime dependency is uvicorn.

    uvicorn recsys.serve:app --port 8000

    GET /recommend?user_id=42&k=10   ranked recommendations
    GET /healthz                     liveness and readiness
    GET /metrics                     Prometheus text format
"""
from __future__ import annotations

import bisect
import json
import os
import threading
import time
from urllib.parse import parse_qs

import joblib

from .recommender import Recommender

BUCKETS_MS = [1, 2, 5, 10, 20, 50, 100, 250, 500, 1000]


class Metrics:
    """Request counters and a latency histogram, exported in Prometheus format."""

    def __init__(self):
        self.lock = threading.Lock()
        self.requests = {}                       # (path, status) -> count
        self.bucket_counts = [0] * (len(BUCKETS_MS) + 1)
        self.latency_sum_ms = 0.0
        self.fallbacks = 0

    def observe(self, path, status, ms):
        with self.lock:
            self.requests[(path, status)] = self.requests.get((path, status), 0) + 1
            if path == "/recommend":
                self.bucket_counts[bisect.bisect_left(BUCKETS_MS, ms)] += 1
                self.latency_sum_ms += ms

    def render(self) -> str:
        with self.lock:
            lines = ["# TYPE recsys_requests_total counter"]
            for (path, status), n in sorted(self.requests.items()):
                lines.append(f'recsys_requests_total{{path="{path}",status="{status}"}} {n}')
            lines.append("# TYPE recsys_request_latency_ms histogram")
            running = 0
            for edge, n in zip(BUCKETS_MS, self.bucket_counts):
                running += n
                lines.append(f'recsys_request_latency_ms_bucket{{le="{edge}"}} {running}')
            running += self.bucket_counts[-1]
            lines.append(f'recsys_request_latency_ms_bucket{{le="+Inf"}} {running}')
            lines.append(f"recsys_request_latency_ms_sum {self.latency_sum_ms:.3f}")
            lines.append(f"recsys_request_latency_ms_count {running}")
            lines.append("# TYPE recsys_cold_start_fallbacks_total counter")
            lines.append(f"recsys_cold_start_fallbacks_total {self.fallbacks}")
            return "\n".join(lines) + "\n"


class Service:
    def __init__(self, model_path: str):
        blob = joblib.load(model_path)
        self.recommender = Recommender(blob["store"], blob["ranker"], blob["n_candidates"], use_ann=True)
        self.user_index = {int(raw): idx for idx, raw in enumerate(blob["raw_user_ids"].tolist())}
        self.raw_item_ids = blob["raw_item_ids"]
        self.titles = blob["item_titles"]
        self.metrics = Metrics()

    def recommend(self, raw_user_id: int, k: int) -> dict:
        idx = self.user_index.get(raw_user_id)
        if idx is None:
            # Cold start: a user the model has never seen gets the most popular items.
            with self.metrics.lock:
                self.metrics.fallbacks += 1
            items, source = self.recommender.popular(k), "popularity_fallback"
        else:
            items, source = self.recommender.recommend(idx, k), "two_stage"
        return {
            "user_id": raw_user_id,
            "source": source,
            "items": [{"item_id": int(self.raw_item_ids[i]), "title": self.titles[i]} for i in items.tolist()],
        }


_service = None


def get_service() -> Service:
    global _service
    if _service is None:
        _service = Service(os.environ.get("MODEL_PATH", "artifacts/model.joblib"))
    return _service


def handle(service: Service, path: str, query: str):
    """Pure request handler: returns (status, content_type, body). Easy to unit test."""
    if path == "/healthz":
        return 200, "application/json", json.dumps({"status": "ok", "items": len(service.raw_item_ids)})
    if path == "/metrics":
        return 200, "text/plain; version=0.0.4", service.metrics.render()
    if path == "/recommend":
        params = parse_qs(query)
        try:
            user_id = int(params["user_id"][0])
            k = int(params.get("k", ["10"])[0])
        except (KeyError, ValueError):
            return 400, "application/json", json.dumps({"error": "user_id (int) is required, k must be an int"})
        if not 1 <= k <= 100:
            return 400, "application/json", json.dumps({"error": "k must be between 1 and 100"})
        return 200, "application/json", json.dumps(service.recommend(user_id, k))
    return 404, "application/json", json.dumps({"error": "not found"})


async def app(scope, receive, send):
    if scope["type"] == "lifespan":
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                get_service()  # load the model and build the index before taking traffic
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                await send({"type": "lifespan.shutdown.complete"})
                return
    if scope["type"] != "http":
        return
    service = get_service()
    start = time.perf_counter()
    try:
        status, ctype, body = handle(service, scope["path"], scope.get("query_string", b"").decode())
    except Exception as exc:  # never leak a stack trace to the client
        status, ctype, body = 500, "application/json", json.dumps({"error": type(exc).__name__})
    service.metrics.observe(scope["path"] if status != 404 else "other", status,
                            (time.perf_counter() - start) * 1000.0)
    payload = body.encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", ctype.encode()), (b"content-length", str(len(payload)).encode())]})
    await send({"type": "http.response.body", "body": payload})
