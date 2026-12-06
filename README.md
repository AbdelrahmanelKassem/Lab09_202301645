# KnowledgeLens — Semantic Document Search (Lab 09 practice)

A command-line semantic search engine and retrieval-augmented generation (RAG) pipeline over
the Markdown guides of Labs 02–08 of the CSAI302 course repository. Everything except NumPy
is written in this project: TF-IDF embeddings, exact cosine k-NN, a simplified HNSW index,
chunking, retrieval, prompt construction, an offline extractive answer generator, citation
checks and the insufficient-evidence rule.

## Files

| File | What it does |
|---|---|
| `main.py` | The application (CLI): question, search method, k, diagnostics, chunking and evidence options |
| `chunking.py` | Markdown → sections → word windows (`size`, `overlap`), `Chunk(chunk_id, source, heading, text)` |
| `embedding.py` | TF-IDF embedder (NumPy), shared by chunks and questions |
| `search.py` | Cosine similarity, exact k-NN, recall@k |
| `hnsw.py` | Simplified HNSW: random levels (fixed seed), layers of neighbour lists, entry point, greedy descent + best-first layer-0 search, trace |
| `rag.py` | Retrieval, evidence rule, prompt, extractive answer with citations, citation check, diagnostic output |
| `benchmark.py` | Exact vs HNSW (ef = 10, 50) on 1,000 random 32-d vectors, plus one query trace |
| `evaluate_rag.py`, `rag_questions.json` | The five RAG questions with expected sources; k and chunking comparisons |
| `test_search.py` | 17 unittest tests: exact ranking, HNSW, chunking, citation validity, abstention |
| `fetch_guides.py` | Copies the guides from a clone of the course repository into `data/` |
| `data/labs/labNN/README.md` | The document collection (Labs 02–08 guides, copied from the course repository) |
| `results/` | Saved output of the benchmark, evaluation, tests and two diagnostic runs |
| `REPORT.md` | Design, results, traces, evaluation and limitations |

## Setup

Python 3.12 and NumPy. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

(The course `.venv` already has NumPy, so it can be used instead.)

## Documents

The guides are already included in `data/labs/lab02` … `data/labs/lab08`. To acquire them
again from the course repository:

```powershell
git clone https://github.com/7ossam-amir/csai302-course.git
python fetch_guides.py --repo csai302-course
```

Or point the application straight at a clone: `python main.py "..." --docs csai302-course`
(the folder that contains `labs/labNN/README.md`).

## Run the application

```powershell
python main.py "Why must the log be flushed before a dirty page is written to disk?"
python main.py "What does a compensation log record do during undo?" --method hnsw -k 5
python main.py "What does a compensation log record do during undo?" --show-prompt
python main.py "Which GPU kernel does the Lab 5 hash join use?" --diagnose
python main.py "buffer pool replacement" --search-only -k 5
python main.py                                   # interactive mode
```

| Option | Default | Meaning |
|---|---|---|
| `--method exact\|hnsw` | exact | vector search method |
| `-k` | 3 | chunks retrieved |
| `--chunk-size`, `--overlap` | 100, 20 | chunk size and overlap in words |
| `--min-score` | 0.10 | evidence rule: a chunk is evidence only if its cosine score ≥ this |
| `--min-coverage` | 0.5 | evidence rule: share of question words that must appear in the evidence |
| `--sentence-ratio` | 0.7 | generator: keep sentences scoring ≥ this × the best sentence |
| `--M`, `--ef` | 8, 50 | HNSW parameters |
| `--show-prompt` | off | print the complete prompt before the answer |
| `--diagnose` | off | method, ranked retrieval, HNSW trace, evidence checks, prompt, answer, citations |
| `--search-only` | off | semantic search only (ranked chunks, no answer) |
| `--docs` | `data/` | folder containing `labs/labNN/README.md` |

## Run the experiments and tests

```powershell
python benchmark.py                  # -> results/benchmark.md
python evaluate_rag.py               # -> results/rag_evaluation.md
python -m unittest test_search -v    # 17 tests
```

All randomness uses fixed seeds (302), so retrieval results, recall and traces are the same
on every run; only the millisecond timings change between machines.
