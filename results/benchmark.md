# Vector search benchmark

1000 normalized 32-d vectors, 10 queries, k=10, seed 302. HNSW build 0.06 s, layer sizes (layer 0 first) [1000, 126, 7, 1], entry point 891.

| method | ef | mean recall@10 | mean query time (ms) | similarity computations / query |
|---|---|---|---|---|
| exact k-NN | - | 1.000 | 0.132 | 1000 |
| HNSW M=8 | 10 | 0.660 | 0.156 | 202 |
| HNSW M=8 | 50 | 0.990 | 0.416 | 501 |

Recall@10 per query at ef=10: [0.9, 0.6, 0.7, 0.8, 0.6, 0.5, 0.4, 1.0, 0.4, 0.7]

## Trace of one HNSW query (query 0, ef=10, k=10)

```
entry point: node 891 (top layer 3), ef=10
layer 3: greedy path 891; go down to layer 2 at node 891
layer 2: greedy path 891 -> 746; go down to layer 1 at node 746
layer 1: greedy path 746 -> 613; go down to layer 0 at node 613
layer 0: best-first search from node 613, visited 172 nodes, kept 10 candidates
final candidates (best first): [488, 128, 613, 558, 282, 135, 82, 73, 72, 9]
returned top-10: [488, 128, 613, 558, 282, 135, 82, 73, 72, 9]
exact top-10 for comparison: [488, 128, 613, 642, 558, 282, 135, 82, 73, 72]
recall@10 of this query: 0.9
```
