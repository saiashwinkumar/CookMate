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


def random_diverse_ids(ids, vectors, k=4, threshold=0.80, seed=None):
    """Sample bounded candidate groups; return k distinct records when available."""
    rng = np.random.default_rng(seed)
    ids = list(dict.fromkeys(ids))
    count = min(k, len(ids))
    if count < 1:
        return [], None
    unit = np.asarray([vectors[rid] for rid in ids], dtype=float)
    norms = np.linalg.norm(unit, axis=1, keepdims=True)
    if not np.isfinite(unit).all() or (norms == 0).any():
        raise ValueError('Invalid recipe embedding.')
    unit /= norms
    groups = np.asarray([rng.choice(len(ids), count, replace=False) for _ in range(1024)])
    scores = np.full(len(groups), -1.)
    for a, b in combinations(range(count), 2):
        similarity = np.einsum('ij,ij->i', unit[groups[:, a]], unit[groups[:, b]])
        scores = np.maximum(scores, similarity)
    valid = np.flatnonzero(scores < threshold)
    pool = valid if valid.size else np.flatnonzero(scores <= scores.min() + 1e-9)
    best = scores[pool].min()
    pool = pool[scores[pool] <= best + settings.DIVERSITY_TOLERANCE]
    pick = rng.choice(pool)
    return [ids[index] for index in groups[pick]], float(scores[pick])


def similar_recipe_ids(recipe_id, ids, vectors, *, k=settings.SIMILAR_RECIPE_COUNT,
                       threshold=settings.SIMILAR_RECIPE_THRESHOLD):
    """Rank other available catalog IDs by cosine of their existing vectors."""
    if recipe_id not in vectors or k < 1:
        return []
    query = np.asarray(vectors[recipe_id], dtype=float)
    if query.ndim != 1 or not np.isfinite(query).all() or np.linalg.norm(query) == 0:
        return []
    query = query / np.linalg.norm(query)
    matches = []
    for rid in set(ids):
        if rid == recipe_id or rid not in vectors:
            continue
        vector = np.asarray(vectors[rid], dtype=float)
        if vector.shape != query.shape or not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
            continue
        score = float(np.clip(np.dot(query, vector / np.linalg.norm(vector)), -1., 1.))
        if score > threshold + 1e-12:
            matches.append({'id':rid, 'score':score})
    return sorted(matches, key=lambda match: (-match['score'], str(match['id'])))[:k]
