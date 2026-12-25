"""Retrieval rank metrics, out-of-scope probes and full discovery evaluation."""

from collections.abc import Iterable
from time import perf_counter

import pandas as pd
from qdrant_client import QdrantClient

from evaluations.cases import out_of_scope_queries, retrieval_cases, search_queries
from src.retrieval.catalog import RecipeCatalog
from src.retrieval.qdrant import search_recipes
from src.schemas.state import initialise_cookmate_state
from src.workflows.discovery import discover


def evaluate_retrieval(
    cases: Iterable[tuple] = retrieval_cases, *, client: QdrantClient
) -> pd.DataFrame:
    rows = []
    for query, relevant_ids in cases:
        start = perf_counter()
        hits = search_recipes(client, query, limit=5)
        retrieved_ids = [hit.id for hit in hits]
        retrieved_names = [hit.payload["recipe_name"] for hit in hits]
        relevant_ranks = [
            rank
            for rank, recipe_id in enumerate(retrieved_ids, start=1)
            if recipe_id in relevant_ids
        ]
        reciprocal_rank = 1 / min(relevant_ranks) if relevant_ranks else 0
        rows.append(
            {
                "query": query,
                "hit@1": bool(relevant_ids.intersection(retrieved_ids[:1])),
                "hit@3": bool(relevant_ids.intersection(retrieved_ids[:3])),
                "hit@5": bool(relevant_ids.intersection(retrieved_ids[:5])),
                "reciprocal_rank": reciprocal_rank,
                "top_score": (hits[0].score if hits else None),
                "retrieved": retrieved_names,
                "latency_seconds": round(perf_counter() - start, 3),
            }
        )
    return pd.DataFrame(rows)


def retrieval_metrics(results: pd.DataFrame) -> dict:
    return {
        "hit@1": results["hit@1"].mean(),
        "hit@3": results["hit@3"].mean(),
        "hit@5": results["hit@5"].mean(),
        "mrr@5": results["reciprocal_rank"].mean(),
    }


def evaluate_out_of_scope(
    client: QdrantClient, queries: Iterable[str] = out_of_scope_queries
) -> pd.DataFrame:
    rows = []
    for query in queries:
        hits = search_recipes(client, query, limit=1)
        rows.append(
            {
                "query": query,
                "retrieved": hits[0].payload["recipe_name"] if hits else None,
                "similarity": round(hits[0].score, 4) if hits else None,
            }
        )
    return pd.DataFrame(rows)


def evaluate_discovery(
    catalog: RecipeCatalog, queries: Iterable[str] = search_queries
) -> pd.DataFrame:
    evaluation = []
    for query in queries:
        start = perf_counter()
        try:
            result = discover(
                initialise_cookmate_state(), "user_message", catalog=catalog, message=query
            )
            evaluation.append(
                {
                    "query": query,
                    "criteria": result["search_criteria"],
                    "candidate_count": len(result["candidate_recipes"]),
                    "recommendations": [card["recipe_name"] for card in result["recommendations"]],
                    "latency_seconds": round(perf_counter() - start, 2),
                    "error": None,
                }
            )
        except Exception as exc:
            evaluation.append({"query": query, "error": str(exc)})
    return pd.DataFrame(evaluation)
