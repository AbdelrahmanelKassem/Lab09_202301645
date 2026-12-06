"""Steps 3-6 of the pipeline: retrieve, check the evidence, build the prompt, answer, cite.

    question --embed--> query vector --exact k-NN or HNSW--> top-k chunks (ranked, with scores)
             --evidence rule--> enough evidence?  no -> "insufficient evidence" answer
             --prompt--> numbered context + instructions (shown with --show-prompt)
             --extractive generator--> answer sentences copied from the chunks, each cited [n]
             --citation check--> every [n] must point to a chunk that was really retrieved

Answer generation is offline and extractive: the "model" picks sentences from the retrieved
chunks instead of writing new text. It cannot invent facts or source ids, and the prompt it
would give a real language model is still built and shown.

Evidence rule (all configurable; a high similarity alone is never treated as proof):
  1. The question must have a usable embedding (at least one word known to the corpus).
  2. A retrieved chunk counts as evidence only if its cosine score >= min_score.
  3. Coverage: at least min_coverage of the question's content words must appear in the
     evidence chunks. Words found nowhere in the evidence are reported as "unsupported
     terms"; they reveal unrelated questions and many false premises.
  4. Generation must find at least one sentence that shares a question word; otherwise the
     passages were similar in general but do not answer this question.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from chunking import Chunk
from embedding import TfidfEmbedder, tokenize
from hnsw import HNSWIndex, format_trace
from search import exact_knn

INSUFFICIENT = "Insufficient evidence: the course guides do not support an answer to this question."


@dataclass
class Retrieved:
    rank: int        # 1 = best; also the passage number [rank] used in the prompt and answer
    chunk: Chunk
    score: float     # cosine similarity between question and chunk


@dataclass
class RAGResult:
    question: str
    method: str
    k: int
    retrieved: list[Retrieved]
    prompt: str
    answer: str
    citations: list[Retrieved]           # the retrieved chunks the answer cites
    abstained: bool
    evidence: dict = field(default_factory=dict)
    hnsw_trace: dict | None = None


class KnowledgeLens:
    def __init__(self, chunks: list[Chunk], *, min_score: float = 0.10, min_coverage: float = 0.5,
                 M: int = 8, ef: int = 50, seed: int = 302, max_sentences: int = 3,
                 min_sentence_ratio: float = 0.7) -> None:
        if not chunks:
            raise ValueError("no chunks to index")
        self.chunks = chunks
        self.min_score, self.min_coverage = min_score, min_coverage
        self.max_sentences, self.min_sentence_ratio = max_sentences, min_sentence_ratio
        self.embedder = TfidfEmbedder().fit([self._index_text(c) for c in chunks])
        self.vectors = self.embedder.embed_many([self._index_text(c) for c in chunks])
        self.hnsw = HNSWIndex(M=M, ef=ef, seed=seed).build(self.vectors)

    @staticmethod
    def _index_text(chunk: Chunk) -> str:
        return chunk.heading + " " + chunk.text   # the heading adds topic words to the chunk

    # ----------------------------------------------------------------- retrieval
    def retrieve(self, question: str, k: int = 3, method: str = "exact") -> tuple[np.ndarray, list[Retrieved]]:
        query = self.embedder.embed(question)
        if not query.any():
            return query, []                  # no usable embedding: nothing to search with
        if method == "exact":
            ids, scores = exact_knn(self.vectors, query, k)
        elif method == "hnsw":
            ids, scores = self.hnsw.search(query, k)
        else:
            raise ValueError("method must be 'exact' or 'hnsw'")
        return query, [Retrieved(rank, self.chunks[int(i)], float(s))
                       for rank, (i, s) in enumerate(zip(ids, scores), start=1)]

    # ----------------------------------------------------------------- evidence rule
    def check_evidence(self, question: str, query: np.ndarray, retrieved: list[Retrieved]) -> dict:
        known, unknown = self.embedder.known_terms(question)
        terms = known + unknown
        evidence = [r for r in retrieved if r.score >= self.min_score]
        evidence_terms = set()
        for r in evidence:
            evidence_terms.update(tokenize(self._index_text(r.chunk)))
        covered = [t for t in terms if t in evidence_terms]
        coverage = len(covered) / len(terms) if terms else 0.0
        checks = {
            "usable embedding": bool(query.any()),
            f"top score >= {self.min_score}": bool(evidence),
            f"term coverage >= {self.min_coverage}": coverage >= self.min_coverage,
        }
        return {"question_terms": terms, "unknown_terms": unknown,
                "unsupported_terms": [t for t in terms if t not in evidence_terms],
                "coverage": round(coverage, 2), "evidence_ranks": [r.rank for r in evidence],
                "checks": checks, "passed": all(checks.values())}

    # ----------------------------------------------------------------- prompt
    @staticmethod
    def build_prompt(question: str, retrieved: list[Retrieved]) -> str:
        context = "\n\n".join(f"[{r.rank}] (chunk {r.chunk.chunk_id}, {r.chunk.source}, section: {r.chunk.heading})\n"
                              f"{r.chunk.text}" for r in retrieved) or "(no passages retrieved)"
        return ("You are KnowledgeLens, an assistant for the CSAI302 lab guides.\n"
                "Answer the question using ONLY the numbered evidence passages below.\n"
                "Cite every factual statement with the passage number in brackets, e.g. [2].\n"
                "Do not use outside knowledge and do not cite passages that are not listed.\n"
                "If the passages do not contain the answer, or the question assumes something the\n"
                "passages do not say, reply exactly: \"" + INSUFFICIENT + "\"\n\n"
                f"Evidence:\n{context}\n\nQuestion: {question}\nAnswer:")

    # ----------------------------------------------------------------- generation
    def generate(self, question: str, query: np.ndarray, evidence: list[Retrieved]) -> tuple[str, list[Retrieved]]:
        """Extractive answer: pick up to max_sentences sentences from the evidence chunks.

        Sentences are ranked by cosine similarity to the question. A sentence is taken only if
        its similarity is at least min_sentence_ratio x the best sentence's similarity, and it
        contains a question word that the answer does not cover yet, so the answer gathers
        different parts of the question (possibly from different chunks) instead of repeating
        itself. Each sentence is followed by the number of the chunk it was copied from.
        """
        question_terms = set(tokenize(question))
        scored = []
        for r in evidence:
            for sentence in re.split(r"(?<=[.!?])\s+", r.chunk.text):
                if is_answer_sentence(sentence):
                    sim = float(self.embedder.embed(sentence) @ query)
                    scored.append((sim, r.rank, sentence.strip(), r))
        scored.sort(key=lambda item: (-item[0], item[1]))
        if not scored or scored[0][0] <= 0:
            return "", []
        floor = self.min_sentence_ratio * scored[0][0]   # weak sentences do not join the answer
        chosen, covered = [], set()
        for sim, _, sentence, r in scored:
            new_terms = (set(tokenize(sentence)) & question_terms) - covered
            if sim >= floor and new_terms:
                chosen.append((sentence, r))
                covered |= new_terms
            if len(chosen) == self.max_sentences:
                break
        if not chosen:
            return "", []
        answer = " ".join(f"{sentence} [{r.rank}]" for sentence, r in chosen)
        cited = sorted({r.rank: r for _, r in chosen}.values(), key=lambda r: r.rank)
        return answer, cited

    # ----------------------------------------------------------------- the whole pipeline
    def ask(self, question: str, k: int = 3, method: str = "exact") -> RAGResult:
        query, retrieved = self.retrieve(question, k, method)
        trace = self.hnsw.last_trace if method == "hnsw" and retrieved else None
        prompt = self.build_prompt(question, retrieved)
        evidence = self.check_evidence(question, query, retrieved)
        if not evidence["passed"]:
            failed = [name for name, ok in evidence["checks"].items() if not ok]
            evidence["reason"] = "failed: " + ", ".join(failed)
            return RAGResult(question, method, k, retrieved, prompt, INSUFFICIENT, [], True, evidence, trace)
        usable = [r for r in retrieved if r.rank in evidence["evidence_ranks"]]
        answer, cited = self.generate(question, query, usable)
        if not answer:
            evidence["reason"] = "generation found no sentence that answers the question"
            return RAGResult(question, method, k, retrieved, prompt, INSUFFICIENT, [], True, evidence, trace)
        evidence["reason"] = "all checks passed"
        result = RAGResult(question, method, k, retrieved, prompt, answer, cited, False, evidence, trace)
        assert citations_valid(result), "generator cited a passage that was not retrieved"
        return result


def is_answer_sentence(sentence: str) -> bool:
    """A complete statement: at least 6 words, starts with a capital letter or digit (not a piece
    cut at a chunk's start), ends with '.' or '!' (not cut at a chunk's end, not a question)."""
    sentence = sentence.strip()
    return (len(sentence.split()) >= 6 and (sentence[0].isupper() or sentence[0].isdigit())
            and sentence[-1] in ".!")


def citations_valid(result: RAGResult) -> bool:
    """Every [n] in the answer must name a retrieved passage; abstentions must cite nothing."""
    numbers = {int(n) for n in re.findall(r"\[(\d+)\]", result.answer)}
    ranks = {r.rank for r in result.retrieved}
    if result.abstained:
        return not numbers and not result.citations
    return bool(numbers) and numbers <= ranks and numbers == {r.rank for r in result.citations}


# --------------------------------------------------------------------- printing
def format_result(result: RAGResult, *, show_prompt: bool = False, diagnose: bool = False) -> str:
    out = []
    if diagnose:
        ev = result.evidence
        out.append("=== 1. Query ===")
        out.append(f"question : {result.question}")
        out.append(f"method   : {result.method}   k={result.k}")
        out.append(f"terms    : {ev['question_terms']}   (unknown to the corpus: {ev['unknown_terms'] or 'none'})")
        out.append("\n=== 2. Retrieval (ranked) ===")
        if not result.retrieved:
            out.append("no passages retrieved (the question has no usable embedding)")
        for r in result.retrieved:
            mark = "evidence" if r.rank in ev["evidence_ranks"] else "below threshold"
            out.append(f"[{r.rank}] score {r.score:.3f}  {r.chunk.chunk_id:<9} {r.chunk.source}  ({mark})")
            out.append(f"     section: {r.chunk.heading}")
            out.append(f"     text   : {r.chunk.text[:160]}...")
        if result.hnsw_trace:
            out.append("\n--- HNSW trace (chunk numbers are positions in the index) ---")
            out.append(format_trace(result.hnsw_trace))
            out.append("returned nodes as chunks: " + ", ".join(
                f"{n} = {result.retrieved[i].chunk.chunk_id}" for i, n in enumerate(result.hnsw_trace["result"])))
        out.append("\n=== 3. Evidence rule ===")
        for name, ok in ev["checks"].items():
            out.append(f"{'PASS' if ok else 'FAIL'}  {name}")
        out.append(f"coverage {ev['coverage']}; unsupported terms: {ev['unsupported_terms'] or 'none'}")
        out.append(f"decision: {ev['reason']}")
        stage = ("retrieval/evidence" if result.abstained and ev["reason"].startswith("failed")
                 else "generation" if result.abstained else "none (answer produced)")
        out.append(f"stage that stopped the answer: {stage}")
    if show_prompt or diagnose:
        out.append(("\n=== 4. Prompt ===" if diagnose else "----- prompt -----"))
        out.append(result.prompt)
    if not diagnose:
        out.append(f"Question: {result.question}   [method={result.method}, k={result.k}]")
        out.append("Retrieved:")
        for r in result.retrieved:
            out.append(f"  [{r.rank}] {r.score:.3f}  {r.chunk.chunk_id:<9} {r.chunk.source} / {r.chunk.heading}")
    out.append(("\n=== 5. Answer ===" if diagnose else "\nAnswer:"))
    out.append(result.answer)
    unsupported = result.evidence.get("unsupported_terms")
    if not result.abstained and unsupported:
        out.append(f"Warning: these question words appear in none of the evidence passages: {', '.join(unsupported)}. "
                   "The question may assume something the guides do not say; check the premise.")
    out.append(("\n=== 6. Citations ===" if diagnose else "\nSources:"))
    if not result.citations:
        out.append("  (none)")
    for r in result.citations:
        out.append(f"  [{r.rank}] chunk {r.chunk.chunk_id} -> {r.chunk.source} / {r.chunk.heading}")
    if diagnose:
        out.append(f"citations valid (each [n] is a retrieved chunk): {citations_valid(result)}")
    return "\n".join(out)
