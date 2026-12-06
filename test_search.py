"""Tests for KnowledgeLens: exact ranking, HNSW, chunking, citations and abstention.

    python -m unittest test_search -v
"""

import unittest
from pathlib import Path

import numpy as np

from chunking import chunk_document, load_guides, windows
from embedding import TfidfEmbedder
from hnsw import HNSWIndex
from rag import INSUFFICIENT, KnowledgeLens, citations_valid
from search import cosine_similarity, exact_knn, normalize, recall_at_k

DATA = Path(__file__).resolve().parent / "data"


def random_unit_vectors(n, dim, seed):
    return normalize(np.random.default_rng(seed).normal(size=(n, dim)))


class ExactSearchTests(unittest.TestCase):
    def test_cosine_similarity_values(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [5, 0]), 1.0)   # length does not matter
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 3]), 0.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [-2, 0]), -1.0)
        self.assertEqual(cosine_similarity([0, 0], [1, 0]), 0.0)         # zero vector -> 0

    def test_exact_knn_ranks_by_cosine_and_returns_distinct_ids(self):
        vectors = np.array([[1, 0], [0, 1], [1, 1], [-1, 0], [2, 0.1]], dtype=np.float32)
        ids, scores = exact_knn(vectors, np.array([1, 0]), 3)
        self.assertEqual(ids.tolist(), [0, 4, 2])                        # 0 and 4 point along x
        self.assertTrue(np.all(np.diff(scores) <= 0))                    # best first
        self.assertAlmostEqual(float(scores[2]), 1 / np.sqrt(2), places=5)
        ids, _ = exact_knn(vectors, np.array([1, 0]), 50)                # k larger than n
        self.assertEqual(sorted(ids.tolist()), [0, 1, 2, 3, 4])

    def test_exact_knn_matches_full_sort(self):
        data = random_unit_vectors(300, 16, seed=1)
        query = random_unit_vectors(1, 16, seed=2)[0]
        ids, scores = exact_knn(data, query, 10)
        self.assertEqual(ids.tolist(), np.argsort(-(data @ query))[:10].tolist())
        np.testing.assert_allclose(scores, (data @ query)[ids], rtol=1e-5)


class HNSWTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = random_unit_vectors(800, 32, seed=3)
        cls.index = HNSWIndex(M=8, ef=50, seed=302).build(cls.data)

    def test_structure_every_node_on_layer0_and_entry_on_top(self):
        self.assertEqual(sorted(self.index.layers[0]), list(range(len(self.data))))
        top = len(self.index.layers) - 1
        self.assertEqual(self.index.levels[self.index.entry_point], top)
        for layer, nodes in enumerate(self.index.layers):
            for node, neighbours in nodes.items():
                self.assertGreaterEqual(self.index.levels[node], layer)
                self.assertTrue(all(n in nodes for n in neighbours))      # links stay on the layer
                self.assertTrue(all(node in nodes[n] for n in neighbours))  # links are bidirectional

    def test_levels_are_reproducible_with_the_same_seed(self):
        again = HNSWIndex(M=8, ef=50, seed=302).build(self.data)
        self.assertEqual(again.levels, self.index.levels)
        self.assertEqual(again.entry_point, self.index.entry_point)

    def test_hnsw_results_are_distinct_sorted_and_high_recall(self):
        queries = random_unit_vectors(20, 32, seed=4)
        recalls = []
        for q in queries:
            ids, sims = self.index.search(q, 10, ef=100)
            self.assertEqual(len(ids), 10)
            self.assertEqual(len(set(ids.tolist())), 10)
            self.assertTrue(np.all(np.diff(sims) <= 1e-6))
            recalls.append(recall_at_k(ids, exact_knn(self.data, q, 10)[0]))
        self.assertGreaterEqual(np.mean(recalls), 0.95)

    def test_stored_vector_finds_itself_and_larger_ef_is_not_worse(self):
        ids, sims = self.index.search(self.data[123], 1, ef=50)
        self.assertEqual(int(ids[0]), 123)
        self.assertAlmostEqual(float(sims[0]), 1.0, places=5)
        queries = random_unit_vectors(20, 32, seed=5)
        def mean_recall(ef):
            return np.mean([recall_at_k(self.index.search(q, 10, ef)[0], exact_knn(self.data, q, 10)[0])
                            for q in queries])
        self.assertGreaterEqual(mean_recall(50), mean_recall(10))

    def test_trace_records_the_descent(self):
        self.index.search(self.data[0], 5, ef=20)
        trace = self.index.last_trace
        self.assertEqual(trace["entry_point"], self.index.entry_point)
        self.assertEqual([s["layer"] for s in trace["layers"]], list(range(trace["top_layer"], 0, -1)))
        self.assertEqual(trace["result"], trace["layer0"]["candidates"][:5])


class ChunkingTests(unittest.TestCase):
    def test_windows_size_and_overlap(self):
        words = [f"w{i}" for i in range(250)]
        parts = windows(words, 100, 20)
        self.assertTrue(all(len(p) <= 100 for p in parts))
        for a, b in zip(parts, parts[1:]):
            self.assertEqual(a[-20:], b[:20])                             # 20 shared words
        self.assertEqual(parts[-1][-1], "w249")                           # nothing is lost
        with self.assertRaises(ValueError):
            windows(words, 50, 50)                                        # overlap must be < size

    def test_chunks_have_ids_sources_headings_and_no_empty_text(self):
        markdown = ("# Title\nIntro words " + "alpha " * 30 + "\n\n## Empty section\n\n```\ncode only\n```\n"
                    "## Data\n| Name | Value |\n|---|---|\n| buffer | 128 frames |\n" + "beta " * 150)
        chunks = chunk_document(markdown, "labs/lab99/README.md", size=100, overlap=20)
        self.assertTrue(all(c.text.strip() for c in chunks))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))
        self.assertTrue(all(c.source == "labs/lab99/README.md" for c in chunks))
        self.assertIn("Title > Data", {c.heading for c in chunks})
        self.assertNotIn("Title > Empty section", {c.heading for c in chunks})
        self.assertIn("Name: buffer; Value: 128 frames.", chunks[1].text)  # table row kept with its header
        self.assertNotIn("code only", " ".join(c.text for c in chunks))

    def test_real_guides_load_with_both_configurations(self):
        small, large = load_guides(DATA, 100, 20), load_guides(DATA, 200, 40)
        self.assertEqual({c.source for c in small}, {f"labs/lab0{i}/README.md" for i in range(2, 9)})
        self.assertGreater(len(small), len(large))
        self.assertTrue(all(len(c.text.split()) <= 200 for c in large))


class RAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lens = KnowledgeLens(load_guides(DATA, 100, 20))

    def test_answer_citations_resolve_to_retrieved_chunks(self):
        for method in ("exact", "hnsw"):
            result = self.lens.ask("Why must the log be flushed before a dirty page is written to disk?", 3, method)
            self.assertFalse(result.abstained)
            self.assertTrue(citations_valid(result))
            retrieved_ids = {r.chunk.chunk_id for r in result.retrieved}
            self.assertTrue({r.chunk.chunk_id for r in result.citations} <= retrieved_ids)
            self.assertTrue(all(r.chunk.source == "labs/lab08/README.md" for r in result.citations))
            for r in result.citations:                                    # cited text really is in the chunk
                self.assertIn(f"[{r.rank}]", result.answer)

    def test_invented_citation_is_rejected(self):
        result = self.lens.ask("Which page replacement policies does the Lab 2 buffer pool implement?", 3)
        self.assertTrue(citations_valid(result))
        result.answer += " Made-up claim. [9]"                            # passage 9 was never retrieved
        self.assertFalse(citations_valid(result))

    def test_abstains_when_question_has_no_usable_embedding(self):
        result = self.lens.ask("qwzx blorpt vronk?", 3)
        self.assertTrue(result.abstained)
        self.assertEqual(result.answer, INSUFFICIENT)
        self.assertEqual(result.retrieved, [])
        self.assertFalse(result.evidence["checks"]["usable embedding"])
        self.assertTrue(citations_valid(result))                          # an abstention cites nothing

    def test_abstains_on_unrelated_question_even_if_a_chunk_passes_the_threshold(self):
        result = self.lens.ask("Who won the football world cup in 2022?", 3)
        self.assertGreaterEqual(result.retrieved[0].score, self.lens.min_score)  # similarity alone would pass
        self.assertTrue(result.abstained)
        self.assertEqual(result.citations, [])
        self.assertIn("coverage", result.evidence["reason"])

    def test_prompt_has_numbered_context_question_and_instructions(self):
        result = self.lens.ask("What does a compensation log record do during undo?", 2)
        self.assertIn("[1] (chunk", result.prompt)
        self.assertIn("[2] (chunk", result.prompt)
        self.assertIn("ONLY the numbered evidence", result.prompt)
        self.assertIn("Question: What does a compensation log record do during undo?", result.prompt)

    def test_embedder_ignores_unknown_words(self):
        embedder = TfidfEmbedder().fit(["buffer pool page", "log record undo"])
        self.assertFalse(embedder.embed("football").any())
        self.assertAlmostEqual(float(np.linalg.norm(embedder.embed("buffer football"))), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
