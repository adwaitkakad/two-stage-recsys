# Two Stage Recommender with a C++ Vector Index

A recommendation system built the way large products build them. Stage 1 retrieves a few hundred candidates fast. Stage 2 ranks them with a stronger model. The result is served over HTTP with latency metrics.

The index and the ALS model are written from scratch. There is no FAISS, no hnswlib and no implicit library. Stage 1 can also run on a PyTorch two tower model.

## What is inside

| Part | File | What it does |
|---|---|---|
| Vector index | `cpp/hnsw.cpp` | HNSW approximate nearest neighbour search in C++17, called from Python through ctypes |
| Retrieval model | `recsys/als.py` | Implicit feedback ALS matrix factorization in NumPy |
| Retrieval model, neural | `recsys/two_tower.py` | PyTorch two tower model trained with in-batch sampled softmax and logQ correction |
| Inner product search | `recsys/ann.py` | Turns maximum inner product search into L2 search so HNSW can serve ALS scores |
| Features | `recsys/features.py` | One feature function shared by training and serving |
| Ranker | `recsys/pipeline.py` | Gradient boosted trees trained on stage 1 candidates |
| Serving | `recsys/api.py`, `recsys/serve.py` | FastAPI app with `/recommend`, `/healthz`, Prometheus `/metrics` and `/docs` |
| Benchmarks | `scripts/` | Index benchmark, load test, results report |
| Tests | `tests/` | 12 tests, run in CI |

## How a request flows

```
GET /recommend?user_id=42
        |
        v
user embedding  ->  HNSW index (C++)  ->  200 candidates, seen items removed
        |
        v
8 features per candidate  ->  gradient boosted ranker  ->  top 10
```

A user the model has never seen gets the most popular items. That fallback is counted in `/metrics`.

## Run it

```
pip install -r requirements-train.txt
make test        # compile the index and run the tests
make data        # download MovieLens 1M
make train       # tune ALS, train the ranker, evaluate, save artifacts/model.joblib
make train-tt    # same pipeline with the PyTorch two tower model, saved to artifacts_tt/
make bench       # HNSW against brute force
make serve       # start the API on port 8000
make loadtest    # in a second terminal
make report      # write RESULTS.md and RESULTS_two_tower.md from the measured numbers
```

No download is needed for a first try. `make synthetic` trains on generated data.

To serve the two tower model, start the API with `MODEL_PATH=artifacts_tt/model.joblib make serve`.

## ALS against two tower

Both models produce one vector per user and one per item, so the index, the features and the ranker do not change. `make train` and `make train-tt` evaluate them on the same test split. Compare `RESULTS.md` with `RESULTS_two_tower.md` and report whichever wins. A tuned ALS often beats a simple neural model on MovieLens, and saying so honestly is a good interview answer.

## How the evaluation avoids leakage

Each user's history is split by time. The oldest 70% trains ALS. The next 15% labels the ranker. The newest 15% is the test set and nothing sees it before the final evaluation. ALS settings are picked on the middle 15%.

Four systems are compared on the same test users: a popularity baseline, ALS alone, ALS plus ranker with exact search, and ALS plus ranker with HNSW. The last two should match. That shows the approximate index costs no quality.

## Results

`RESULTS.md` holds the numbers. `make report` rebuilds it from `artifacts/`, so it never contains a number that was not measured.

The copy in this repo comes from a 2 core cloud sandbox and the synthetic dataset. Synthetic quality numbers only prove the pipeline works. Run `make all` and `make report` for MovieLens numbers on your machine and use those.

Measured on that sandbox:

* HNSW, 100,000 vectors, 64 dimensions, one thread: recall@10 of 0.996 at 16,228 QPS, which is 14.8 times NumPy brute force.
* Serving, 2,000 items, concurrency 4: 577 QPS, p50 6.7 ms, p99 10.7 ms, 0 errors in 8,665 requests. The load generator shared the 2 cores with the server.
* Ranker on synthetic data: NDCG@10 0.1268 against 0.1195 for ALS alone and 0.1076 for popularity. HNSW and exact search gave the same score.

## Design decisions worth knowing

* **Why two stages.** Scoring every item with the ranker is too slow at scale. Retrieval is cheap and wide. Ranking is costly and narrow.
* **Why the extra coordinate in the index.** ALS scores are inner products. Inner product is not a distance, so a graph index can miss long vectors. Adding one coordinate makes every item the same length. Then the nearest L2 neighbour is the largest inner product.
* **Why the neighbour selection heuristic.** HNSW keeps a link only if the candidate is closer to the node than to the links already kept. This spreads links in different directions and keeps clustered data reachable.
* **Why one feature function.** Training and serving call the same code. Different feature code in the two paths is a common cause of silent quality loss.
* **Why logQ correction.** In-batch negatives are sampled by popularity, so popular items get punished too often. Subtracting the log of the sampling probability removes that bias.
* **Why ctypes.** The C library releases the Python GIL during search, so searches can run on several threads.

## Known limits

* The index is built in memory at startup and has no delete or save.
* ALS loops over users in Python. It is fine for MovieLens 1M and too slow for 100 million rows.
* The ranker is pointwise. A listwise objective such as LambdaMART is the next step.
* The two tower model has fixed settings and no tuning step yet.
* The sandbox had no PyTorch or FastAPI. The two tower model, the FastAPI app, their two tests, the Dockerfile and the CI workflow were written but not run there. The sandbox load test used the plain ASGI app in `recsys/serve.py`.
