# RAG evaluation output

Settings: method=exact, k=3, chunks 100 words / overlap 20, min_score 0.10, min_coverage 0.5, TF-IDF embedding.

## Five questions

| id | type | retrieved (rank, chunk, score, section) | expected | sections hit | evidence rule | supported? |
|---|---|---|---|---|---|---|
| Q1 | direct factual | [1] lab02#05 0.294 Replacement policies (bench_buffer.py)<br>[2] lab02#00 0.271 Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption<br>[3] lab02#04 0.244 Replacement policies (bench_buffer.py) | labs/lab02/README.md | 1/1 ['Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption'] | coverage 0.83, all checks passed | yes |
| Q2 | paraphrased | [1] lab03#10 0.236 Part 3 — Large data in object storage, metadata in PostgreSQL<br>[2] lab08#13 0.190 What survives a crash<br>[3] lab02#01 0.146 Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption | labs/lab03/README.md | 1/1 ['Large data in object storage, metadata in PostgreSQL'] | coverage 0.8, all checks passed | yes |
| Q3 | two passages | [1] lab04#24 0.359 R-tree vs linear scan<br>[2] lab04#25 0.345 R-tree vs linear scan<br>[3] lab04#26 0.273 Summary | labs/lab04/README.md | 1/2 ['R-tree vs linear scan'] | coverage 0.89, all checks passed | yes |
| Q4 | unrelated | [1] lab03#11 0.133 Part 4 — TLS for database connections<br>[2] lab02#00 0.000 Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption<br>[3] lab02#01 0.000 Lab 2 — Buffer Pool, Row vs Column Storage, Page Encryption | unsupported | 0/0  | coverage 0.2, failed: term coverage >= 0.5 | correct abstention |
| Q5 | misleading premise | [1] lab05#09 0.379 Part 3 — Compare hash joins<br>[2] lab05#10 0.189 Part 3 — Compare hash joins<br>[3] lab05#00 0.133 Lab 5 — ORM, Safe Queries, and Query Execution | unsupported | 0/0  | coverage 0.71, all checks passed | answered, premise warning: table, gpu |

## Answers and citations

**Q1 (direct factual)** Which page replacement policies does the Lab 2 buffer pool implement?

- Answer: File: replacers.py; What it is: Replacement policies: LRU, Clock, LRU-K (K=2), 2Q. [2] File: buffer_pool.py; What it is: Buffer pool manager: page table, pin count, dirty flag, hit/miss. [2]
- Citations: [2] lab02#00 (labs/lab02/README.md)
- Unsupported question terms: ['implement']
- Expected: LRU, Clock, LRU-K (K=2) and 2Q (file table of the Lab 2 guide).

**Q2 (paraphrased)** How can a database keep big files outside its tables and only store a small record pointing to them?

- Answer: Keeping only a pointer keeps the database small; the cost is that two systems must be kept consistent. [1]
- Citations: [1] lab03#10 (labs/lab03/README.md)
- Unsupported question terms: ['outside', 'big']
- Expected: Put the file bytes in object storage and keep only metadata/a pointer in PostgreSQL; the cost is keeping two systems consistent.

**Q3 (two passages)** How does an LSM tree handle writes, and why is an R-tree faster than a linear scan for window queries?

- Answer: A query is a 0.2° × 0.2° window. [1] Workload: balanced (50% insert); R-tree: 11,146; Linear scan: 563; R-tree nodes visited per query: 9.7. [1]
- Citations: [1] lab04#24 (labs/lab04/README.md)
- Unsupported question terms: ['handle']
- Expected: LSM: writes go to an in-memory memtable and are flushed sequentially as immutable SSTables (cheap sequential writes, later compaction). R-tree: a window query visits about 10-14 nodes instead of comparing all 20,000+ points (53x faster on the read-heavy workload).

**Q4 (unrelated)** Who won the football world cup in 2022?

- Answer: Insufficient evidence: the course guides do not support an answer to this question.
- Citations: none
- Unsupported question terms: ['won', 'football', 'cup', '2022']
- Expected: Unsupported: the guides do not cover this. The system must abstain.

**Q5 (misleading premise)** Which GPU kernel does the Lab 5 hash join use to probe the build table?

- Answer: The scalar join builds a dictionary from each key on the left to its row positions, then probes that dictionary for every key on the right. [1]
- Citations: [1] lab05#09 (labs/lab05/README.md)
- Unsupported question terms: ['table', 'gpu']
- Expected: Unsupported premise: Lab 5 compares a scalar hash join with a vectorized NumPy one that may use SIMD CPU kernels; no GPU is involved. The system should abstain or reject the premise.

## Comparisons on Q3: How does an LSM tree handle writes, and why is an R-tree faster than a linear scan for window queries?

Same embedding model (TF-IDF fitted on the chunks of that configuration) and same search method (exact).

| configuration | chunks indexed | retrieved (rank, chunk, score, section) | sections hit | answer cites |
|---|---|---|---|---|
| k=2, 100/20 | 174 | [1] lab04#24 0.359 R-tree vs linear scan<br>[2] lab04#25 0.345 R-tree vs linear scan | 1/2 ['R-tree vs linear scan'] | lab04#24 |
| k=5, 100/20 | 174 | [1] lab04#24 0.359 R-tree vs linear scan<br>[2] lab04#25 0.345 R-tree vs linear scan<br>[3] lab04#26 0.273 Summary<br>[4] lab04#19 0.268 B+ tree vs LSM tree<br>[5] lab04#01 0.267 Run (Windows PowerShell) | 2/2 ['LSM tree', 'R-tree vs linear scan'] | lab04#24 |
| k=3, 100/20 | 174 | [1] lab04#24 0.359 R-tree vs linear scan<br>[2] lab04#25 0.345 R-tree vs linear scan<br>[3] lab04#26 0.273 Summary | 1/2 ['R-tree vs linear scan'] | lab04#24 |
| k=3, 200/40 | 107 | [1] lab04#14 0.394 R-tree vs linear scan<br>[2] lab04#15 0.290 Summary<br>[3] lab04#01 0.288 Run (Windows PowerShell) | 1/2 ['R-tree vs linear scan'] | lab04#14 |

Answers:

- **k=2, 100/20**: A query is a 0.2° × 0.2° window. [1] Workload: balanced (50% insert); R-tree: 11,146; Linear scan: 563; R-tree nodes visited per query: 9.7. [1]
- **k=5, 100/20**: A query is a 0.2° × 0.2° window. [1] Workload: balanced (50% insert); R-tree: 11,146; Linear scan: 563; R-tree nodes visited per query: 9.7. [1]
- **k=3, 100/20**: A query is a 0.2° × 0.2° window. [1] Workload: balanced (50% insert); R-tree: 11,146; Linear scan: 563; R-tree nodes visited per query: 9.7. [1]
- **k=3, 200/40**: A query is a 0.2° × 0.2° window. [1] Workload: balanced (50% insert); R-tree: 11,146; Linear scan: 563; R-tree nodes visited per query: 9.7. [1] A window query visits about 10–14 nodes of a height-4 tree instead of comparing against all 20,000+ points, so the R-tree is 53× faster on the read-heavy workload. [1]
