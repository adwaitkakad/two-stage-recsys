"""FastAPI front end for the recommender.

    uvicorn recsys.api:app --port 8000

    GET /recommend?user_id=42&k=10   ranked recommendations
    GET /healthz                     liveness and readiness
    GET /metrics                     Prometheus text format
    GET /docs                        interactive API docs

The model logic lives in recsys.serve.Service. This file only handles HTTP.
"""
from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from .serve import get_service

KNOWN_PATHS = {"/recommend", "/healthz", "/metrics"}


class Item(BaseModel):
    item_id: int
    title: str


class Recommendations(BaseModel):
    user_id: int
    source: str
    items: list[Item]


class Health(BaseModel):
    status: str
    items: int


@asynccontextmanager
async def lifespan(_: FastAPI):
    get_service()  # load the model and build the index before taking traffic
    yield


app = FastAPI(title="Two Stage Recommender", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def record_metrics(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    path = request.url.path if request.url.path in KNOWN_PATHS else "other"
    get_service().metrics.observe(path, response.status_code, (time.perf_counter() - start) * 1000.0)
    return response


# Plain `def` endpoints run in FastAPI's thread pool. The C++ search releases the GIL,
# so several requests can search the index at the same time.
@app.get("/recommend", response_model=Recommendations)
def recommend(user_id: int, k: int = Query(10, ge=1, le=100)):
    return get_service().recommend(user_id, k)


@app.get("/healthz", response_model=Health)
def healthz():
    return {"status": "ok", "items": len(get_service().raw_item_ids)}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return get_service().metrics.render()
