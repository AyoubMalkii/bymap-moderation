"""Latency per request for POST /moderate/text (extension).

    python scripts/latency.py                          # in-process (FastAPI TestClient)
    python scripts/latency.py --url http://localhost:8000   # against a running server / container

Sends every text of the dataset 5 times (1,200 requests) after a warm-up and
writes p50 / p95 / p99 to results/latency.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from moderation.data import load_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="base URL of a running server; default: in-process")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    if args.url:
        import httpx
        client = httpx.Client(base_url=args.url, timeout=10)
        mode = f"http {args.url}"
    else:
        from fastapi.testclient import TestClient
        from moderation.api import app
        client = TestClient(app)
        mode = "in-process TestClient"

    texts = list(load_dataset()["text"])
    for t in texts[:20]:  # warm-up
        client.post("/moderate/text", json={"text": t})

    timings, steps = [], {}
    for _ in range(args.repeat):
        for t in texts:
            start = time.perf_counter()
            r = client.post("/moderate/text", json={"text": t})
            timings.append((time.perf_counter() - start) * 1000)
            steps[r.json()["step"]] = steps.get(r.json()["step"], 0) + 1

    q = statistics.quantiles(timings, n=100)
    out = {"mode": mode, "requests": len(timings), "p50_ms": round(q[49], 2), "p95_ms": round(q[94], 2),
           "p99_ms": round(q[98], 2), "mean_ms": round(statistics.mean(timings), 2),
           "steps": steps, "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"}
    (ROOT / "results").mkdir(exist_ok=True)
    name = "latency_http.json" if args.url else "latency.json"
    (ROOT / "results" / name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
