"""KnowledgeLens: semantic search and RAG over the CSAI302 lab guides (command line).

    python main.py "Why must the log be flushed before a dirty page is written?"
    python main.py "What is write skew?" --method hnsw -k 5
    python main.py "What does a CLR do?" --show-prompt          # print the prompt before the answer
    python main.py "What does a CLR do?" --diagnose             # full pipeline inspection
    python main.py "..." --chunk-size 200 --overlap 40 --min-score 0.15 --min-coverage 0.6
    python main.py --search-only "buffer pool replacement" -k 5  # semantic search, no answer
    python main.py                                              # interactive: ask several questions
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chunking import load_guides
from rag import KnowledgeLens, format_result

HERE = Path(__file__).resolve().parent
DEFAULT_DOCS = HERE / "data"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="KnowledgeLens: semantic search and RAG over the CSAI302 lab guides")
    p.add_argument("question", nargs="?", help="natural-language question (omit for interactive mode)")
    p.add_argument("--method", choices=["exact", "hnsw"], default="exact", help="vector search method")
    p.add_argument("-k", type=int, default=3, help="number of chunks to retrieve")
    p.add_argument("--chunk-size", type=int, default=100, help="chunk size in words")
    p.add_argument("--overlap", type=int, default=20, help="overlap between chunks in words")
    p.add_argument("--min-score", type=float, default=0.10, help="evidence rule: minimum cosine score")
    p.add_argument("--min-coverage", type=float, default=0.5,
                   help="evidence rule: fraction of question words that must appear in the evidence")
    p.add_argument("--sentence-ratio", type=float, default=0.7,
                   help="generation: keep sentences scoring >= this fraction of the best sentence")
    p.add_argument("--M", type=int, default=8, help="HNSW: neighbours per node per layer")
    p.add_argument("--ef", type=int, default=50, help="HNSW: candidate list size at query time")
    p.add_argument("--show-prompt", action="store_true", help="print the complete prompt before the answer")
    p.add_argument("--diagnose", action="store_true",
                   help="show method, ranked retrieval, evidence checks, prompt, answer and citations")
    p.add_argument("--search-only", action="store_true", help="only print the ranked chunks")
    p.add_argument("--docs", type=Path, default=DEFAULT_DOCS,
                   help="folder that contains labs/labNN/README.md (default: bundled data/)")
    return p


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")   # the guides contain characters such as em dashes
    args = build_parser().parse_args()
    if args.k <= 0:
        raise SystemExit("k must be positive")
    chunks = load_guides(args.docs, args.chunk_size, args.overlap)
    lens = KnowledgeLens(chunks, min_score=args.min_score, min_coverage=args.min_coverage, M=args.M, ef=args.ef,
                         min_sentence_ratio=args.sentence_ratio)
    print(f"Indexed {len(chunks)} chunks from {len({c.source for c in chunks})} guides "
          f"(chunk {args.chunk_size} words, overlap {args.overlap}; {lens.embedder.dim}-d TF-IDF; "
          f"HNSW M={args.M} ef={args.ef} layers {lens.hnsw.layer_sizes()})\n")

    def run(question: str) -> None:
        if args.search_only:
            _, retrieved = lens.retrieve(question, args.k, args.method)
            if not retrieved:
                print("No usable embedding: none of the question's words occur in the guides.")
            for r in retrieved:
                print(f"[{r.rank}] {r.score:.3f}  {r.chunk.chunk_id:<9} {r.chunk.source} / {r.chunk.heading}\n"
                      f"     {r.chunk.text[:200]}...")
            return
        result = lens.ask(question, args.k, args.method)
        print(format_result(result, show_prompt=args.show_prompt, diagnose=args.diagnose))

    if args.question:
        run(args.question)
        return
    print("Interactive mode: type a question, or an empty line to quit.")
    while True:
        try:
            question = input("\nquestion> ").strip()
        except EOFError:
            break
        if not question:
            break
        run(question)


if __name__ == "__main__":
    main()
