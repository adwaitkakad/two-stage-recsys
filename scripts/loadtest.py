"""Closed-loop load test for the serving API. Standard library only.

    python scripts/loadtest.py --url http://127.0.0.1:8000 --users 3000 --concurrency 8 --seconds 20
Writes artifacts/loadtest.json.
"""
import argparse
import http.client
import json
import os
import random
import threading
import time
from urllib.parse import urlparse


def worker(host, port, user_ids, deadline, latencies, errors, seed):
    rng = random.Random(seed)
    conn = http.client.HTTPConnection(host, port, timeout=10)
    while time.perf_counter() < deadline:
        uid = rng.choice(user_ids)
        t = time.perf_counter()
        try:
            conn.request("GET", f"/recommend?user_id={uid}&k=10")
            resp = conn.getresponse()
            resp.read()
            ok = resp.status == 200
        except Exception:
            ok = False
            conn.close()
            conn = http.client.HTTPConnection(host, port, timeout=10)
        if ok:
            latencies.append((time.perf_counter() - t) * 1000.0)
        else:
            errors.append(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--users", type=int, default=3000, help="sample raw user ids from 0..users-1 (MovieLens ids start at 1)")
    ap.add_argument("--first-user", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--out", default="artifacts/loadtest.json")
    args = ap.parse_args()

    u = urlparse(args.url)
    user_ids = list(range(args.first_user, args.first_user + args.users))
    latencies, errors = [], []
    deadline = time.perf_counter() + args.seconds
    threads = [threading.Thread(target=worker, args=(u.hostname, u.port, user_ids, deadline, latencies, errors, i))
               for i in range(args.concurrency)]
    start = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - start

    latencies.sort()
    pct = lambda p: latencies[min(int(len(latencies) * p), len(latencies) - 1)] if latencies else float("nan")
    out = {"concurrency": args.concurrency, "seconds": round(elapsed, 1), "requests": len(latencies),
           "errors": len(errors), "qps": round(len(latencies) / elapsed, 1),
           "p50_ms": round(pct(0.50), 2), "p95_ms": round(pct(0.95), 2), "p99_ms": round(pct(0.99), 2)}
    print(json.dumps(out, indent=2))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
