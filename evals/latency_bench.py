"""
Latency benchmark for the Enterprise Agentic RAG API.

Measures wall-clock time of POST /query and reports the backend's own
guardrails/graph split so you can see where the time goes.

Usage:
    python -m evals.latency_bench            # default: 4 queries against localhost:8000
    python -m evals.latency_bench --runs 6 --url http://127.0.0.1:8000
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request


DEFAULT_QUERIES = [
    "How do I configure Intel SRIOV on Kubernetes?",
    "hello",
    "Explain pod autoscaling in Kubernetes",
    "What can you do?",
]


def wait_for_server(url: str, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise SystemExit(f"Server at {url} did not come up within {timeout}s")


def post_query(url: str, question: str, thread_id: str) -> dict:
    payload = json.dumps({"q": question, "thread_id": thread_id}).encode()
    req = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    # 300s: Groq free-tier 429s trigger SDK backoffs of 20-34s *per call*, and
    # the baseline pipeline makes 5+ sequential calls, so a single request can
    # legitimately take minutes when throttled.
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.load(resp)
    body["_wall_s"] = time.perf_counter() - started
    return body


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/query")
    parser.add_argument("--runs", type=int, default=len(DEFAULT_QUERIES))
    parser.add_argument("--warmup", type=int, default=1, help="untimed requests before measuring")
    parser.add_argument(
        "--delay",
        type=float,
        default=4.0,
        help="seconds between requests — Groq free tier throttles back-to-back "
             "calls with 429s (26-34s SDK backoffs) and skews the results",
    )
    args = parser.parse_args()

    base_url = args.url.rsplit("/", 1)[0]
    wait_for_server(base_url)

    print(f"{'#':>2}  {'wall':>7}  {'guard':>7}  {'graph':>7}  {'chunks':>6}  query")
    print("-" * 78)

    walls = []
    # Warm-up run(s): pays first-request costs (model load, TLS, Groq cold start)
    for i in range(args.warmup):
        try:
            # Unique message so the warm-up never populates the guardrails cache
            # for the queries we are about to time.
            post_query(args.url, f"warmup probe {i} {int(time.time())}", f"bench-warmup-{i}")
        except urllib.error.URLError as exc:
            print(f"warmup failed: {exc}")
            return 1
        time.sleep(args.delay)

    for i in range(args.runs):
        q = DEFAULT_QUERIES[i % len(DEFAULT_QUERIES)]
        thread_id = f"bench-{i}-{int(time.time())}"
        try:
            out = post_query(args.url, q, thread_id)
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"request failed: {exc}")
            return 1

        t = out.get("timings") or {}
        walls.append(out["_wall_s"])
        print(
            f"{i:>2}  {out['_wall_s']:>6.2f}s  "
            f"{t.get('guardrails_ms', 0) / 1000:>6.2f}s  "
            f"{t.get('graph_ms', 0) / 1000:>6.2f}s  "
            f"{len(out.get('sources') or []):>6}  "
            f"{q[:44]}",
            flush=True,
        )
        time.sleep(args.delay)

    print("-" * 78)
    print(
        f"mean {statistics.mean(walls):.2f}s   "
        f"median {statistics.median(walls):.2f}s   "
        f"min {min(walls):.2f}s   max {max(walls):.2f}s   "
        f"(n={len(walls)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
