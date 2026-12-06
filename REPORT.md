# Lab 09 Practice — KnowledgeLens: report

Student ID: 202301645

Application: `main.py` + `chunking.py`, `embedding.py`, `search.py`, `hnsw.py`, `rag.py` ·
Vector experiment: `benchmark.py` → `results/benchmark.md` · RAG evaluation: `evaluate_rag.py` +
`rag_questions.json` → `results/rag_evaluation.md` · Tests: `test_search.py` →
`results/test_output.txt` (17 passed) · Diagnostic examples: `results/diagnose_example.txt`,
`results/diagnose_misleading.txt`

## 1. Pipeline

```
7 guides ──chunk──> 174 chunks ──TF-IDF fit──> 174 x 1589 unit vectors ──> exact k-NN / HNSW
question ──TF-IDF──> query vector ──top k──> evidence rule ──> prompt ──> extractive answer [n] ──> citation check
```

## 2. Design choices

| Item | Choice and reason |
|---|---|
| Corpus | `labs/lab02`–`lab08/README.md`, bundled in `data/` so results are reproducible even if the repository changes. |
| Chunking | Split at headings first, then into word windows (`size` 100, `overlap` 20 by default). A chunk never mixes two sections, so its heading path (e.g. `Lab 8 … > Write-ahead logging`) describes it. Code blocks are removed; a table row becomes `Header: cell; Header: cell.` so the column names stay with the numbers. Windows under 8 words are dropped, so no empty chunk is indexed. |
| Chunk id | `<lab>#<n>`, e.g. `lab08#07` = 8th chunk of `labs/lab08/README.md`. Unique, and readable in citations. |
| Embedding | TF-IDF written with NumPy: weight `(1 + log tf) · idf`, L2-normalized, so a dot product is the cosine similarity. Stop words removed, light stemming (`flushed→flush`, `policies→policy`). The heading is embedded with the chunk text. No download, deterministic. A question with no known word gets the zero vector = "no usable embedding". |
| Exact search | `scores = normalize(V) @ normalize(q)`, then a stable `argsort`. Every id appears once, so results are distinct. Used as the ground truth for recall. |
| HNSW | Level = `floor(-ln(U) · 1/ln M)`, `random.Random(302)`. On each of its layers a new node is linked to its M nearest nodes already on that layer (exhaustive), in both directions; no pruning. Entry point = first node that reached the highest level. Query: greedy descent on upper layers, then best-first search on layer 0 with a visited set, a candidate heap and a result heap of size `ef`. Returns the best k. Counts similarity computations. |
| Evidence rule | (1) usable embedding; (2) a chunk is evidence only if cosine ≥ 0.10; (3) ≥ 50% of the question's words must occur in the evidence chunks; (4) the generator must find a sentence that shares a question word. Rule 3 exists because similarity alone is not proof: the unrelated question Q4 has a chunk at 0.133 that passes rule 2. |
| Generation | Offline and extractive: sentences of the evidence chunks are ranked by cosine similarity to the question. A sentence is kept if it scores ≥ 0.7 × the best sentence and adds a question word not covered yet (max 3). Each sentence is followed by `[n]`, the number of its chunk. Only complete statements are used (capital start, ends with `.`/`!`, ≥ 6 words), so window-edge fragments and the guides' own discussion questions are skipped. The answer is copied text, so it cannot invent facts or ids. |
| Citations | `citations_valid()` checks that every `[n]` in the answer is a retrieved passage and matches the cited list; `ask()` asserts it. |
| Prompt | Numbered context `[n] (chunk id, source, section)`, the question, and instructions to answer only from the evidence, cite `[n]`, and reply with the insufficient-evidence sentence otherwise. `--show-prompt` prints it. |
| Premise warning | Question words that occur in none of the evidence passages are printed as a warning with the answer (and in `--diagnose`). |

## 3. Vector search experiment

1,000 random normal vectors, 32 dimensions, normalized; 10 query vectors; seed 302; k = 10;
HNSW M = 8. HNSW layer sizes: [1000, 126, 7, 1]. Recall is measured against exact search.

| Method | ef | Mean recall@10 | Mean query time (ms) | Similarity computations / query |
|---|---|---|---|---|
| Exact k-NN | – | 1.000 | 0.132 | 1000 |
| HNSW, M = 8 | 10 | 0.660 | 0.156 | 202 |
| HNSW, M = 8 | 50 | 0.990 | 0.416 | 501 |

Recall per query at ef = 10: 0.9, 0.6, 0.7, 0.8, 0.6, 0.5, 0.4, 1.0, 0.4, 0.7.

**Trade-off.**
- `ef` is the size of the result list kept on layer 0. ef = 10 stops as soon as no candidate
  can beat the 10th result, so it explores few nodes (202 similarities, 20% of exact) and
  misses a third of the true neighbours. ef = 50 explores 2.5× more (501) and reaches 0.99.
  More work buys recall.
- Time: exact search is one NumPy matrix product, while HNSW is a Python loop over the graph,
  so each HNSW similarity costs far more. At n = 1,000 exact search is as fast as ef = 10 and
  3× faster than ef = 50. The computation count is the fair comparison: exact grows linearly
  with n, HNSW roughly with log n, so HNSW wins on large collections.
- Random 32-d data has no clusters, which is the hard case for graph search; neighbours
  are all at similar distances, so a small ef is easily misled.

Timings change from run to run; recall, counts and the trace do not (fixed seed).

### Trace of one HNSW query (query 0, ef = 10, k = 10)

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

Reading it: node 891 is the only node on layer 3, so it is the entry point and has no
neighbours there. On layers 2 and 1 the search moves greedily (891 → 746 → 613). Node 613 is
already the 3rd true neighbour, so layer 0 starts close to the answer. It misses node 642
(true rank 4) and returns node 9 instead, because 642 was not reached before the stop rule.

A trace on the real chunks is in `results/diagnose_example.txt` (entry point 127, layer 1
path 127 → 0 → 149; returned nodes 144, 140, 138 = chunks `lab08#13`, `lab08#09`, `lab08#07`,
the same top 3 as exact search).

## 4. RAG evaluation

Settings: exact search, k = 3, chunks 100 words / overlap 20, min_score 0.10,
min_coverage 0.5, sentence ratio 0.7. Expected sources were written in `rag_questions.json`
before the run.

| # | Type | Question | Expected source |
|---|---|---|---|
| Q1 | direct factual | Which page replacement policies does the Lab 2 buffer pool implement? | `labs/lab02/README.md` (Files table) |
| Q2 | paraphrased | How can a database keep big files outside its tables and only store a small record pointing to them? | `labs/lab03/README.md` (Part 3 — Large data in object storage, metadata in PostgreSQL) |
| Q3 | two passages | How does an LSM tree handle writes, and why is an R-tree faster than a linear scan for window queries? | `labs/lab04/README.md` (LSM tree section + R-tree vs linear scan) |
| Q4 | unrelated | Who won the football world cup in 2022? | unsupported |
| Q5 | misleading premise | Which GPU kernel does the Lab 5 hash join use to probe the build table? | unsupported premise (Lab 5 uses CPU/SIMD, no GPU) |

### Results

| # | Retrieved (chunk, score) | Evidence rule | Answer (shortened) and citations | Supported by the source text? |
|---|---|---|---|---|
| Q1 | lab02#05 0.294, **lab02#00 0.271**, lab02#04 0.244 | coverage 0.83, pass | "Replacement policies: LRU, Clock, LRU-K (K=2), 2Q." [2]; "Buffer pool manager: page table, pin count…" [2] → `lab02#00` | **Yes.** Both sentences are rows of the Lab 2 Files table in `lab02#00`. Complete answer; the second sentence is extra. |
| Q2 | **lab03#10 0.236**, lab08#13 0.190, lab02#01 0.146 | coverage 0.80, pass; warning: `outside`, `big` | "Keeping only a pointer keeps the database small; the cost is that two systems must be kept consistent." [1] → `lab03#10` | **Yes, partly complete.** The sentence is in `lab03#10` (section "Large data in object storage, metadata in PostgreSQL"). It found the right passage with different words (pointer ≈ "small record pointing"); it does not say "object storage" itself. |
| Q3 | lab04#24 0.359, lab04#25 0.345, lab04#26 0.273 | coverage 0.89, pass | "A query is a 0.2° × 0.2° window." [1]; "Workload: balanced…; R-tree: 11,146; Linear scan: 563; …nodes visited per query: 9.7." [1] → `lab04#24` | **Supported but incomplete.** Both sentences are in `lab04#24`, but only the R-tree half is answered and the "why" is weak. No LSM passage was retrieved (see §6). |
| Q4 | lab03#11 0.133, lab02#00 0.000, lab02#01 0.000 | coverage 0.20 → **fail** | "Insufficient evidence…", no citations | **Correct abstention.** `lab03#11` passed the 0.10 threshold, but only 1 of 5 question words occurs in it. |
| Q5 | lab05#09 0.379, lab05#10 0.189, lab05#00 0.133 | coverage 0.71, pass; warning: `table`, `gpu` | "The scalar join builds a dictionary from each key on the left to its row positions, then probes that dictionary for every key on the right." [1] → `lab05#09` | **No (premise not rejected).** The sentence is true and in `lab05#09`, but it does not answer "which GPU kernel"; the guide never mentions a GPU. The system did not abstain; only the warning flags `gpu`. |

Summary: 2/3 answerable questions answered fully from the right source, 1 partly; the
unrelated question was refused; the misleading premise was flagged but not refused. Every
citation resolved to a retrieved chunk (checked automatically).

## 5. k and chunking comparisons (Q3, exact search, same TF-IDF method)

| Configuration | Chunks | Retrieved | Expected sections retrieved | Answer cites |
|---|---|---|---|---|
| k = 2, 100/20 | 174 | lab04#24 0.359, lab04#25 0.345 (both R-tree) | 1/2 | lab04#24 |
| k = 5, 100/20 | 174 | + lab04#26 0.273 Summary, **lab04#19 0.268 B+ tree vs LSM tree**, lab04#01 0.267 Run | **2/2** | lab04#24 |
| k = 3, 100/20 | 174 | lab04#24, lab04#25, lab04#26 | 1/2 | lab04#24 |
| k = 3, 200/40 | 107 | lab04#14 **0.394** R-tree, lab04#15 0.290 Summary, lab04#01 0.288 Run | 1/2 | lab04#14 |

- **k = 2 vs k = 5.** k = 2 retrieves only the R-tree half. k = 5 also brings the LSM passage
  (rank 4), so retrieval recall improves, but it also adds a noisy chunk (`Run (Windows
  PowerShell)`), and the answer does not change (see §6).
- **100/20 vs 200/40.** 200-word chunks hold the whole "R-tree vs linear scan" result in one
  chunk, so the top score rises (0.359 → 0.394) and the answer gains the real "why":
  "A window query visits about 10–14 nodes … instead of comparing against all 20,000+ points,
  so the R-tree is 53× faster on the read-heavy workload." [1]. But each chunk covers more
  text, the index has 107 instead of 174 chunks, and with k = 3 there is still no room for the
  LSM section. Large chunks give more context per hit; small chunks give more distinct
  passages per k.

## 6. Failure analysis

**Q3 fails in two different stages, and `--diagnose` shows which.**

1. *Retrieval failure at k = 3.* The question has two parts. The R-tree part has more words
   and rarer ones (IDF: `linear` 5.07, `faster` 4.09, `window` 3.86, `scan` 3.03) than the LSM
   part (`lsm` 2.80, `write` 2.18), so it dominates the single query vector. All top-3 chunks
   are about the R-tree. One vector for a two-part question favours the part with more and
   rarer words.
2. *Generation failure at k = 5.* Retrieval now has the LSM chunk `lab04#19` (`2/2`
   sections), but the answer still ignores it. The best sentence is the very short "A query
   is a 0.2° × 0.2° window." (0.385; a short sentence has a concentrated TF-IDF vector). The
   floor is 0.7 × 0.385 = 0.270 and the LSM sentence scores 0.247, so it is dropped.
   With `--sentence-ratio 0.5` it is included:
   "…while the LSM tree really writes and merges files. [4]". A lower ratio, however, brought
   unrelated sentences (`row_store.py`, master record) into Q2 during tuning, so 0.7 was kept.

Fixes: split multi-part questions and retrieve for each part; length-normalize sentence scores;
use a neural embedding model so synonyms such as "big files" ≈ "large data" match.

## 7. Limitations

- **TF-IDF matches words, not meaning.** The paraphrase Q2 worked only because "keep",
  "small" and "database" still overlap; a pure-synonym question would fail. Words that are
  not in the evidence (`big`, `outside`) contribute nothing to the match.
- **False premises are not refused.** The coverage rule catches questions whose words are
  missing from the evidence, but Q5 shares 5 of 7 words with the hash-join chunk. The warning
  shows `gpu` (and `table`, a false alarm), but deciding whether the evidence contradicts the
  premise needs a language model or a stronger rule.
- **Extractive answers** copy sentences, so they are grounded but can be incomplete, can
  include extra table rows (Q1), and cannot combine facts into one explanation.
- **HNSW is simplified:** exhaustive neighbour selection makes building O(n²); neighbour lists
  are never pruned; no deletions or persistence. It is slower than NumPy exact search at this
  size even though it computes 50–80% fewer similarities.
- **Thresholds (0.10, 0.5, 0.7) were tuned on these few questions** and are not validated on a
  larger question set.

## 8. Tests (`python -m unittest test_search -v`, 17 passed)

| Area | Tests |
|---|---|
| Exact ranking | cosine values (incl. zero vector); hand-made ranking order, scores and distinct ids, k > n; matches a full sort on 300 random vectors |
| HNSW | every node on layer 0, entry point on the top layer, links bidirectional and on the right layer; same seed → same levels; distinct sorted results with recall@10 ≥ 0.95 at ef = 100; a stored vector finds itself and ef = 50 is not worse than ef = 10; trace follows the layers |
| Chunking | window size/overlap and no lost words, invalid overlap rejected; ids unique, heading path kept, empty/code-only section dropped, table row kept with its header; both configurations load the 7 guides |
| Citation validity | answer citations resolve to retrieved chunks (exact and HNSW); an invented `[9]` is rejected |
| RAG abstention | no usable embedding → abstain with no retrieval; unrelated question abstains although a chunk passes the similarity threshold; prompt contents; unknown words ignored by the embedder |
