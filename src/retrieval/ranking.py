"""Diverse homepage groups and relevance-based candidate reranking."""

from collections.abc import Iterable, Mapping
from itertools import combinations

import numpy as np

from src.config import settings


def diverse_ids(
    ids: Iterable[int | str],
    vectors: Mapping,
    k: int = settings.RECOMMENDATION_COUNT,
    threshold: float = settings.DIVERSITY_THRESHOLD,
    seed: int | None = None,
) -> tuple[list, float | None]:
    """Sample near-optimal groups under the pairwise similarity limit."""

    rng = np.random.default_rng(seed)
    ids = list(dict.fromkeys(ids))
    if not ids:
        return [], None
    X = np.asarray([vectors[i] for i in ids], dtype=float)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if not np.isfinite(X).all() or (norms == 0).any():
        raise ValueError("Invalid recipe embedding.")
    X = X / norms
    sim = X @ X.T

    # Prefer the largest feasible group, then sample among close scores.
    for size in range(min(k, len(ids)), 1, -1):
        groups = np.array(list(combinations(range(len(ids)), size)))
        i, j = np.triu_indices(size, k=1)
        scores = sim[groups[:, i], groups[:, j]].max(axis=1)
        valid = np.flatnonzero(scores < threshold)
        if valid.size:
            best = scores[valid].min()
            pool = valid[scores[valid] <= best + settings.DIVERSITY_TOLERANCE]
            pick = rng.choice(pool)
            selected = [ids[t] for t in groups[pick]]
            return selected, float(scores[pick])
    return [ids[rng.integers(len(ids))]], None


def rerank_candidates(candidates: list[dict], vectors: Mapping) -> list:
    """Balance query relevance against similarity to recipes already selected."""
    scores = {row["id"]: row["score"] for row in candidates}
    chosen = []
    unit = {i: vectors[i] / np.linalg.norm(vectors[i]) for i in scores}

    def mmr(i):
        redundancy = max((float(np.dot(unit[i], unit[j])) for j in chosen), default=0)
        weight = settings.MMR_RELEVANCE
        return weight * scores[i] - (1 - weight) * redundancy

    while scores and len(chosen) < settings.RECOMMENDATION_COUNT:
        best = max(scores, key=mmr)
        chosen.append(best)
        del scores[best]
    return chosen
