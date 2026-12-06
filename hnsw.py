"""A simplified HNSW (Hierarchical Navigable Small World) index, written from scratch.

Idea: every vector is a node in a graph whose edges join nearby vectors. Upper layers hold
few nodes and long jumps ("express lanes"); layer 0 holds every node.

Construction (simplified, as the assignment allows):
  * Each new node draws a random top level  floor(-ln(U) * mL)  with mL = 1 / ln(M), using a
    fixed seed. About 1/M of the nodes reach layer 1, 1/M^2 layer 2, and so on.
  * On every layer from its top level down to 0, the node is linked to (up to) its M nearest
    nodes that are already on that layer, found exhaustively. Links are made in both
    directions. Neighbour lists are not pruned (production HNSW prunes them).
  * The entry point is the node with the highest level (the first node to reach it).

Query:
  * Start at the entry point on the top layer. On each upper layer move greedily to the
    neighbour most similar to the query until no neighbour is better, then drop one layer.
  * On layer 0 run a best-first search: a priority queue of candidates to expand, a set of
    visited nodes, and a result list of the best `ef` nodes seen. Stop when the best
    unexpanded candidate is worse than the worst result. Return the best k (distinct) nodes.
  * Larger ef = more nodes explored = higher recall but slower queries.

Similarity is the cosine similarity of unit vectors (a dot product): larger is closer.
`similarity_count` counts similarity computations, the machine-independent cost of a query.
"""

from __future__ import annotations

import heapq
import math
import random

import numpy as np

from search import normalize


class HNSWIndex:
    def __init__(self, M: int = 8, ef: int = 50, seed: int = 302) -> None:
        if M < 2:
            raise ValueError("M must be at least 2")
        if ef < 1:
            raise ValueError("ef must be at least 1")
        self.M, self.ef, self.seed = M, ef, seed
        self.level_mult = 1.0 / math.log(M)
        self.rng = random.Random(seed)
        self.vectors = np.zeros((0, 0), dtype=np.float32)
        self.levels: list[int] = []                     # levels[node] = top layer of node
        self.layers: list[dict[int, list[int]]] = []    # layers[l][node] = neighbour ids on layer l
        self.entry_point: int | None = None
        self.similarity_count = 0
        self.last_trace: dict | None = None

    def __len__(self) -> int:
        return len(self.levels)

    # ------------------------------------------------------------------ construction
    def random_level(self) -> int:
        return int(-math.log(1.0 - self.rng.random()) * self.level_mult)

    def build(self, vectors: np.ndarray) -> "HNSWIndex":
        self.vectors = normalize(np.asarray(vectors, dtype=np.float32))
        for node in range(len(self.vectors)):
            self._insert(node)
        return self

    def _insert(self, node: int) -> None:
        level = self.random_level()
        self.levels.append(level)
        while len(self.layers) <= level:
            self.layers.append({})
        for layer in range(level + 1):
            existing = list(self.layers[layer])          # nodes already on this layer
            self.layers[layer][node] = []
            if not existing:
                continue
            sims = self.vectors[existing] @ self.vectors[node]   # exhaustive neighbour selection
            nearest = np.argsort(-sims, kind="stable")[: self.M]
            for i in nearest:
                other = existing[int(i)]
                self.layers[layer][node].append(other)  # new node -> neighbour
                self.layers[layer][other].append(node)  # neighbour -> new node
        if self.entry_point is None or level > self.levels[self.entry_point]:
            self.entry_point = node                     # the highest node is the entry point

    # ------------------------------------------------------------------ search
    def _sims(self, query: np.ndarray, ids: list[int]) -> np.ndarray:
        self.similarity_count += len(ids)
        return self.vectors[ids] @ query

    def _greedy(self, query: np.ndarray, start: int, layer: int) -> tuple[int, list[int]]:
        """Upper layer: keep moving to the best neighbour while it improves. Returns (end, path)."""
        current, best = start, float(self._sims(query, [start])[0])
        path = [start]
        while True:
            neighbours = self.layers[layer][current]
            if not neighbours:
                return current, path
            sims = self._sims(query, neighbours)
            i = int(np.argmax(sims))
            if sims[i] <= best:
                return current, path
            current, best = neighbours[i], float(sims[i])
            path.append(current)

    def _search_layer0(self, query: np.ndarray, start: int, ef: int) -> tuple[list[tuple[float, int]], int]:
        """Best-first search on layer 0. Returns ([(similarity, id)] best first, nodes visited)."""
        first = float(self._sims(query, [start])[0])
        visited = {start}
        candidates = [(-first, start)]   # max-heap by similarity (negated): next node to expand
        results = [(first, start)]       # min-heap by similarity: results[0] is the worst kept
        while candidates:
            neg_sim, node = heapq.heappop(candidates)
            if -neg_sim < results[0][0] and len(results) >= ef:
                break                    # best unexpanded candidate cannot improve the results
            fresh = [n for n in self.layers[0][node] if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            for sim, n in zip(self._sims(query, fresh).tolist(), fresh):
                if len(results) < ef or sim > results[0][0]:
                    heapq.heappush(candidates, (-sim, n))
                    heapq.heappush(results, (sim, n))
                    if len(results) > ef:
                        heapq.heappop(results)   # drop the worst so only ef remain
        return sorted(results, reverse=True), len(visited)

    def search(self, query: np.ndarray, k: int, ef: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Approximate k-NN. Returns (ids, similarities) best first; also records last_trace."""
        if k <= 0:
            raise ValueError("k must be positive")
        if self.entry_point is None:
            return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
        ef = max(ef or self.ef, k)        # the result list must hold at least k nodes
        q = normalize(query)
        trace = {"entry_point": self.entry_point, "top_layer": self.levels[self.entry_point],
                 "ef": ef, "layers": []}
        current = self.entry_point
        for layer in range(self.levels[self.entry_point], 0, -1):
            end, path = self._greedy(q, current, layer)
            trace["layers"].append({"layer": layer, "start": current, "path": path, "end": end})
            current = end                 # the best node of this layer is the start one layer down
        found, visited = self._search_layer0(q, current, ef)
        trace["layer0"] = {"start": current, "visited": visited,
                           "candidates": [n for _, n in found]}
        top = found[:k]
        trace["result"] = [n for _, n in top]
        self.last_trace = trace
        return np.array([n for _, n in top], dtype=np.int64), np.array([s for s, _ in top], dtype=np.float32)

    # ------------------------------------------------------------------ inspection
    def layer_sizes(self) -> list[int]:
        return [len(layer) for layer in self.layers]


def format_trace(trace: dict) -> str:
    lines = [f"entry point: node {trace['entry_point']} (top layer {trace['top_layer']}), ef={trace['ef']}"]
    for step in trace["layers"]:
        path = " -> ".join(map(str, step["path"]))
        lines.append(f"layer {step['layer']}: greedy path {path}; go down to layer {step['layer'] - 1} at node {step['end']}")
    l0 = trace["layer0"]
    lines.append(f"layer 0: best-first search from node {l0['start']}, visited {l0['visited']} nodes, "
                 f"kept {len(l0['candidates'])} candidates")
    lines.append(f"final candidates (best first): {l0['candidates']}")
    lines.append(f"returned top-{len(trace['result'])}: {trace['result']}")
    return "\n".join(lines)
