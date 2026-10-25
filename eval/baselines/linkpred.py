"""Baseline (c): link prediction on the facet co-occurrence graph (Science4Cast style).

Nodes are (dimension, value) pairs of the frozen map; two nodes are linked if
some paper has both. For every empty cell (u, v) the score is the Adamic-Adar
sum over common neighbours plus half the length-3 path weight, since two
dimensions alone give a bipartite graph where no pair has a common neighbour.
Ties are broken by the product of the degrees (preferential attachment).
No language model is involved.
"""

from __future__ import annotations

import math
from collections import defaultdict
from itertools import combinations
from typing import Any

from eval.baselines.common import BaselineEnv, Cell, all_cells, cell_key

Node = tuple[str, str]


def _graph(papers: list[dict[str, Any]]) -> dict[Node, set[Node]]:
    adj: dict[Node, set[Node]] = defaultdict(set)
    for p in papers:
        placed = sorted((d, v) for d, v in (p.get("facets") or {}).items() if v not in (None, "", "none"))
        for a, b in combinations(placed, 2):
            adj[a].add(b)
            adj[b].add(a)
    return adj


def score_cells(papers: list[dict[str, Any]], dims: list[dict[str, Any]]) -> list[tuple[Cell, float]]:
    """Empty cells with their scores, best first."""
    adj = _graph(papers)
    scored: list[tuple[float, float, Cell]] = []
    for cell in all_cells(dims):
        (d1, v1), (d2, v2) = cell.items()
        u, v = (d1, v1), (d2, v2)
        if v in adj.get(u, ()) or u not in adj or v not in adj:
            continue
        common = adj[u] & adj[v]
        aa = sum(1.0 / math.log(len(adj[w]) + 1) for w in common)
        l3 = sum(
            1.0 / math.sqrt(len(adj[a]) * len(adj[b]))
            for b in adj[u]
            for a in adj[v]
            if a != u and b != v and a in adj[b]
        )
        scored.append((aa + 0.5 * l3, float(len(adj[u]) * len(adj[v])), cell))
    scored.sort(key=lambda t: (-t[0], -t[1], cell_key(t[2], dims)))
    return [(c, s) for s, _, c in scored]


async def rank_cells(env: BaselineEnv, limit: int = 10) -> list[Cell]:
    return [c for c, _ in score_cells(env.map_papers, env.dims)[:limit]]
