"""RAG evaluation: the five questions of rag_questions.json, then the k and chunking comparisons.

For every question it records the retrieved sources and scores, the answer, the citations and
automatic checks:
  * answerable question  -> supported (auto) if the system answered, every citation is a
                            retrieved chunk, and every cited chunk comes from an expected source.
                            "sections hit" shows which expected sections were retrieved.
  * unanswerable question -> correct if the system abstained. For the misleading question
                            the premise warning (question words found in no evidence) is shown.
The automatic check only looks at sources. Whether each answer sentence really says what the
question asks is judged by hand in REPORT.md.

    python evaluate_rag.py                      # prints and writes results/rag_evaluation.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from chunking import load_guides
from rag import KnowledgeLens, RAGResult, citations_valid

HERE = Path(__file__).resolve().parent
DOCS = HERE / "data"


def sections_hit(result: RAGResult, sections: list[str]) -> list[str]:
    return [s for s in sections if any(s in r.chunk.heading.split(" > ")[-1] for r in result.retrieved)]


def judge(result: RAGResult, q: dict) -> str:
    if q["answerable"]:
        if result.abstained:
            return "NO (abstained)"
        cited = {r.chunk.source for r in result.citations}
        ok = citations_valid(result) and cited <= set(q["expected_sources"])
        return "yes" if ok else "NO (cites an unexpected source)"
    if result.abstained:
        return "correct abstention"
    if result.evidence.get("unsupported_terms"):
        return "answered, premise warning: " + ", ".join(result.evidence["unsupported_terms"])
    return "NO (answered an unsupported question)"


def retrieved_cell(result: RAGResult) -> str:
    if not result.retrieved:
        return "none (no usable embedding)"
    return "<br>".join(f"[{r.rank}] {r.chunk.chunk_id} {r.score:.3f} {r.chunk.heading.split(' > ')[-1]}"
                       for r in result.retrieved)


def cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    spec = json.loads((HERE / "rag_questions.json").read_text(encoding="utf-8"))
    s = spec["settings"]
    out = [f"# RAG evaluation output\n",
           f"Settings: method={s['method']}, k={s['k']}, chunks {s['chunk_size']} words / overlap {s['overlap']}, "
           f"min_score 0.10, min_coverage 0.5, TF-IDF embedding.\n"]

    lens = KnowledgeLens(load_guides(DOCS, s["chunk_size"], s["overlap"]))
    out.append("## Five questions\n")
    out.append("| id | type | retrieved (rank, chunk, score, section) | expected | sections hit | evidence rule | supported? |")
    out.append("|---|---|---|---|---|---|---|")
    details = []
    for q in spec["questions"]:
        result = lens.ask(q["question"], s["k"], s["method"])
        hit = sections_hit(result, q["expected_sections"])
        out.append(f"| {q['id']} | {q['type']} | {retrieved_cell(result)} | "
                   f"{', '.join(q['expected_sources']) or 'unsupported'} | "
                   f"{len(hit)}/{len(q['expected_sections'])} {hit if hit else ''} | "
                   f"coverage {result.evidence['coverage']}, {result.evidence['reason']} | {judge(result, q)} |")
        cites = "; ".join(f"[{r.rank}] {r.chunk.chunk_id} ({r.chunk.source})" for r in result.citations) or "none"
        details.append(f"**{q['id']} ({q['type']})** {q['question']}\n\n"
                       f"- Answer: {result.answer}\n- Citations: {cites}\n"
                       f"- Unsupported question terms: {result.evidence['unsupported_terms'] or 'none'}\n"
                       f"- Expected: {q['expected_answer']}\n")
    out.append("\n## Answers and citations\n")
    out += details

    target = next(q for q in spec["questions"] if q["id"] == spec["comparison_question"])
    out.append(f"## Comparisons on {target['id']}: {target['question']}\n")
    out.append("Same embedding model (TF-IDF fitted on the chunks of that configuration) and same "
               "search method (exact).\n")
    out.append("| configuration | chunks indexed | retrieved (rank, chunk, score, section) | sections hit | answer cites |")
    out.append("|---|---|---|---|---|")
    configs = [("k=2, 100/20", 100, 20, 2), ("k=5, 100/20", 100, 20, 5),
               ("k=3, 100/20", 100, 20, 3), ("k=3, 200/40", 200, 40, 3)]
    cache = {}
    answers = []
    for name, size, overlap, k in configs:
        if (size, overlap) not in cache:
            cache[size, overlap] = KnowledgeLens(load_guides(DOCS, size, overlap))
        system = cache[size, overlap]
        result = system.ask(target["question"], k, "exact")
        hit = sections_hit(result, target["expected_sections"])
        cites = ", ".join(r.chunk.chunk_id for r in result.citations) or "none"
        out.append(f"| {name} | {len(system.chunks)} | {retrieved_cell(result)} | {len(hit)}/2 {hit} | {cites} |")
        answers.append(f"- **{name}**: {result.answer}")
    out.append("\nAnswers:\n")
    out += answers

    text = "\n".join(out) + "\n"
    print(text)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "rag_evaluation.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
