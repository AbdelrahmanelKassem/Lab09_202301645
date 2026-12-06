"""Vector search experiment: exact k-NN versus HNSW (ef = 10 and ef = 50) on synthetic data.

Data: 1,000 random 32-d vectors and 10 random query vectors, normal distribution, scaled to
length 1, fixed seed. k = 10, HNSW M = 8. Exact search is the ground truth: recall@10 of
a method = |its top 10 ∩ exact top 10| / 10, averaged over the 10 queries.

Reported per setting: mean recall@10, mean query time (ms), mean similarity computations per
query (machine-independent cost). Also prints the trace of one HNSW query.

    python benchmark.py                       # the required experiment, also written to results/
    python benchmark.py --n 5000 --dim 64     # bigger data, same procedure
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from hnsw import HNSWIndex, format_trace
from search import exact_knn, normalize, recall_at_k

HERE = Path(__file__).resolve().parent


def make_vectors(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    return normalize(rng.normal(size=(n, dim)).astype(np.float32))


def timed(search, queries, repeats: int = 20) -> tuple[list, float]:
    """Run every query `repeats` times and return (results, mean ms per query)."""
    start = time.perf_counter()
    for _ in range(repeats):
        results = [search(q) for q in queries]
    ms = 1000 * (time.perf_counter() - start) / (repeats * len(queries))
    return results, ms


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--queries", type=int, default=10)
    p.add_argument("-k", type=int, default=10)
    p.add_argument("--M", type=int, default=8)
    p.add_argument("--seed", type=int, default=302)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    data = make_vectors(args.n, args.dim, rng)
    queries = make_vectors(args.queries, args.dim, rng)

    t0 = time.perf_counter()
    index = HNSWIndex(M=args.M, seed=args.seed).build(data)
    build_s = time.perf_counter() - t0

    truth, exact_ms = timed(lambda q: exact_knn(data, q, args.k)[0], queries)
    rows = [("exact k-NN", "-", 1.0, exact_ms, float(args.n))]
    for ef in (10, 50):
        index.similarity_count = 0
        found, ms = timed(lambda q: index.search(q, args.k, ef)[0], queries, repeats=1)
        comps = index.similarity_count / len(queries)
        _, ms = timed(lambda q: index.search(q, args.k, ef)[0], queries)
        recall = float(np.mean([recall_at_k(f, t) for f, t in zip(found, truth)]))
        rows.append((f"HNSW M={args.M}", str(ef), recall, ms, comps))

    lines = [f"# Vector search benchmark",
             "",
             f"{args.n} normalized {args.dim}-d vectors, {args.queries} queries, k={args.k}, seed {args.seed}. "
             f"HNSW build {build_s:.2f} s, layer sizes (layer 0 first) {index.layer_sizes()}, "
             f"entry point {index.entry_point}.",
             "",
             "| method | ef | mean recall@10 | mean query time (ms) | similarity computations / query |",
             "|---|---|---|---|---|"]
    for name, ef, recall, ms, comps in rows:
        lines.append(f"| {name} | {ef} | {recall:.3f} | {ms:.3f} | {comps:.0f} |")
    per_query = [recall_at_k(index.search(q, args.k, 10)[0], t) for q, t in zip(queries, truth)]
    lines += ["", f"Recall@10 per query at ef=10: {[round(r, 1) for r in per_query]}"]

    index.search(queries[0], args.k, 10)
    lines += ["", "## Trace of one HNSW query (query 0, ef=10, k=10)", "", "```",
              format_trace(index.last_trace),
              f"exact top-10 for comparison: {truth[0].tolist()}",
              f"recall@10 of this query: {recall_at_k(index.last_trace['result'], truth[0]):.1f}", "```"]

    text = "\n".join(lines) + "\n"
    print(text)
    (HERE / "results").mkdir(exist_ok=True)
    if (args.n, args.dim, args.queries, args.k, args.M, args.seed) == (1000, 32, 10, 10, 8, 302):
        (HERE / "results" / "benchmark.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
