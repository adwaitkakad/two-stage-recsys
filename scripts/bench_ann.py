"""Benchmarks the C++ HNSW index against exact brute force search.

    python scripts/bench_ann.py --n 100000 --dim 64
Writes artifacts/ann_bench.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from recsys.ann import HNSWIndex  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--queries", type=int, default=1000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--out", default="artifacts/ann_bench.json")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    # Clustered vectors: closer to real embeddings than uniform noise.
    centres = rng.normal(size=(256, args.dim)).astype(np.float32)
    data = centres[rng.integers(0, 256, args.n)] + 0.5 * rng.normal(size=(args.n, args.dim)).astype(np.float32)
    queries = centres[rng.integers(0, 256, args.queries)] + 0.5 * rng.normal(size=(args.queries, args.dim)).astype(np.float32)

    t = time.perf_counter()
    index = HNSWIndex(args.dim, M=args.M, ef_construction=200, max_elements=args.n)
    index.add(data)
    build_s = time.perf_counter() - t

    t = time.perf_counter()
    d2 = (queries ** 2).sum(1)[:, None] - 2 * queries @ data.T + (data ** 2).sum(1)[None, :]
    truth = np.argpartition(d2, args.k, axis=1)[:, :args.k]
    brute_s = time.perf_counter() - t
    brute_qps = args.queries / brute_s

    rows = []
    print(f"n={args.n} dim={args.dim} M={args.M} build={build_s:.1f}s  brute force (NumPy/BLAS) = {brute_qps:.0f} QPS")
    for ef in (16, 32, 64, 128, 256):
        t = time.perf_counter()
        labels, _ = index.search(queries, args.k, ef)
        s = time.perf_counter() - t
        recall = float(np.mean([len(set(labels[i]) & set(truth[i])) / args.k for i in range(args.queries)]))
        qps = args.queries / s
        rows.append({"ef": ef, f"recall@{args.k}": round(recall, 4), "qps": round(qps), "speedup_vs_brute": round(qps / brute_qps, 1)})
        print(f"  ef={ef:<4d} recall@{args.k}={recall:.4f}  {qps:8.0f} QPS  ({qps / brute_qps:.1f}x brute force)")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"n": args.n, "dim": args.dim, "M": args.M, "build_seconds": round(build_s, 1),
                   "brute_force_qps": round(brute_qps), "single_thread": True, "results": rows}, f, indent=2)


if __name__ == "__main__":
    main()
