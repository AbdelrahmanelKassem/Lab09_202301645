"""Step 2 of the pipeline: turn text into vectors with TF-IDF (implemented with NumPy).

  * Tokens: lower-case words, stop words removed, a light stemmer ("flushed" -> "flush",
    "pages" -> "page") so small spelling variants still match.
  * The vocabulary and IDF weights are learned from the chunks (fit). A word that appears in
    few chunks gets a high IDF, so rare technical words ("CLR", "LSN") dominate the vector.
  * Vector entry for word w: (1 + log tf) * idf(w). The vector is L2-normalized, so the dot
    product of two vectors is their cosine similarity.
  * A query word that never appears in the corpus has no dimension, so it is ignored. If no
    query word is known, the query vector is all zeros: "no usable embedding".

Chunks and questions are embedded by the same fitted model. No download is needed and the
result is deterministic, which makes the experiments repeatable.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = set("""
a about above after again all also am an and any are as at be because been before being below
between both but by can could did do does doing done down during each else few for from further
had has have having he her here hers him his how i if in into is it its itself just let like
lab labs me more most must my no nor not now of off on once only or other our out over own
same she should so some such than that the their them then there these they this those through
to too under until up use used uses using very was we were what when where which while who whom
why will with would yes yet you your
""".split())


def stem(word: str) -> str:
    """A very small suffix stripper; enough to match 'flushed'/'flush', 'pages'/'page' and
    'policies'/'policy'."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-len(suffix)]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if len(w) > 1 and w not in STOPWORDS]


class TfidfEmbedder:
    def __init__(self) -> None:
        self.vocabulary: dict[str, int] = {}   # term -> dimension
        self.idf = np.zeros(0, dtype=np.float32)

    @property
    def dim(self) -> int:
        return len(self.vocabulary)

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        if not texts:
            raise ValueError("cannot fit an embedder on an empty corpus")
        document_frequency = Counter()
        for text in texts:
            document_frequency.update(set(tokenize(text)))
        terms = sorted(document_frequency)
        self.vocabulary = {term: i for i, term in enumerate(terms)}
        n = len(texts)
        self.idf = np.array([math.log((1 + n) / (1 + document_frequency[t])) + 1.0 for t in terms],
                            dtype=np.float32)
        return self

    def embed(self, text: str) -> np.ndarray:
        """Unit-length TF-IDF vector, or the zero vector if no word of `text` is known."""
        vector = np.zeros(self.dim, dtype=np.float32)
        for term, count in Counter(tokenize(text)).items():
            if term in self.vocabulary:
                i = self.vocabulary[term]
                vector[i] = (1 + math.log(count)) * self.idf[i]
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector

    def embed_many(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)

    def known_terms(self, text: str) -> tuple[list[str], list[str]]:
        """Split the (stemmed) terms of a text into those in the vocabulary and unknown ones."""
        terms = list(dict.fromkeys(tokenize(text)))
        return [t for t in terms if t in self.vocabulary], [t for t in terms if t not in self.vocabulary]
