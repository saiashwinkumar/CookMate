"""LangGraph discovery, including homepage, search, browse and recipe selection."""

import logging
from hashlib import sha256
from collections.abc import Iterable
from functools import cache

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from src.agents.search import parse_search
from src.config import settings
from src.ingestion.enrichment import enrich_recipe
from src.retrieval.catalog import RecipeCatalog
from src.retrieval.qdrant import search_recipes
from src.retrieval.ranking import diverse_ids, random_diverse_ids, rerank_candidates
from src.schemas.review import initialise_agent_state
from src.schemas.search import RecipeSearchCriteria
from src.schemas.state import CookMateState, DiscoveryState
from src.tools.summary import get_recipe_summary
from src.workflows.events import validate_event
from src.workflows.review import begin_recipe_review
from src.workflows.state import render_response, review_update

logger = logging.getLogger(__name__)


def cards(ids: Iterable[int | str], catalog: RecipeCatalog) -> list[dict]:
    if catalog.listings:
        return [catalog.listings[rid].card for rid in ids]
    return [{"recipe_id": rid, **get_recipe_summary(catalog.recipes[rid])} for rid in ids]


def card_response(ids: Iterable[int | str], catalog: RecipeCatalog) -> dict:
    rows = cards(ids, catalog)
    return {
        "recommendations": rows,
        "response": {
            "type": "recipe_cards",
            "data": {"recipes": rows},
            "message": "Here are some recipes you might enjoy." if rows else "No verified matches.",
        },
    }


def home_recommendations_node(s: DiscoveryState, runtime: Runtime[RecipeCatalog]) -> dict:
    catalog = runtime.context
    seed = int.from_bytes(sha256((s.get('recommendation_seed') or s['session_id']).encode()).digest()[:8], 'big')
    ids, _ = (random_diverse_ids(sorted(catalog.listings, key=str), catalog.discovery_vectors, seed=seed) if catalog.listings
              else diverse_ids(sorted(catalog.recipes, key=str), catalog.vectors, seed=seed))
    return {"selected_ids": ids, "recommendation_query": ""}


def browse_catalog_node(s: DiscoveryState, runtime: Runtime[RecipeCatalog]) -> dict:
    return {
        **card_response(runtime.context.listings or runtime.context.recipes, runtime.context),
        "recommendation_query": "",
    }


def format_cards_node(s: DiscoveryState, runtime: Runtime[RecipeCatalog]) -> dict:
    return card_response(s["selected_ids"], runtime.context)


def respond_node(state: DiscoveryState, runtime: Runtime[RecipeCatalog]) -> dict:
    return {"response": render_response(state, runtime.context)}


def parse_search_node(s: DiscoveryState) -> dict:
    payload = s["payload"]
    text = payload["query"] if s["event"] == "search_recipes" else payload["message"]
    criteria = parse_search(text)
    return {"recommendation_query": text, "search_criteria": criteria.model_dump()}


def retrieve_candidates_node(s: DiscoveryState, runtime: Runtime[RecipeCatalog]) -> dict:
    catalog = runtime.context
    criteria = RecipeSearchCriteria.model_validate(s["search_criteria"])
    ids = [rid for rid in catalog.listings or catalog.recipes if catalog.eligible(rid, criteria)]
    if not ids:
        return {"candidate_recipes": []}
    if catalog.client is None:
        raise ValueError("Recipe search requires an open Qdrant client.")
    if catalog.listings:
        from qdrant_client import models
        from src.retrieval.embeddings import embed_query
        from src.retrieval.qdrant import instructed_query
        by_point = {catalog.listings[rid].point_id: rid for rid in ids}
        hits = catalog.client.query_points(
            collection_name=catalog.recipe_collection or settings.RAG_RECIPE_COLLECTION,
            query=embed_query(instructed_query(catalog.recipe_collection or settings.RAG_RECIPE_COLLECTION, criteria.semantic_query)),
            query_filter=models.Filter(must=[models.HasIdCondition(has_id=list(by_point))]),
            limit=len(ids) if catalog.exclusive else settings.SEARCH_CANDIDATE_LIMIT, with_payload=False,
        ).points
        if catalog.exclusive:
            from src.retrieval.india import hybrid_candidates
            return {'candidate_recipes': hybrid_candidates(hits, criteria.semantic_query, catalog)}
        return {'candidate_recipes': [{'id': by_point[hit.id], 'score': hit.score} for hit in hits]}
    hits = search_recipes(
        catalog.client,
        criteria.semantic_query,
        ids=ids,
        limit=settings.SEARCH_CANDIDATE_LIMIT,
        with_payload=False,
    )
    return {"candidate_recipes": [{"id": hit.id, "score": hit.score} for hit in hits]}


def rerank_candidates_node(s: DiscoveryState, runtime: Runtime[RecipeCatalog]) -> dict:
    return {"selected_ids": rerank_candidates(s["candidate_recipes"], runtime.context.discovery_vectors or runtime.context.vectors)}


def select_recipe_node(state: CookMateState, runtime: Runtime[RecipeCatalog]) -> dict:
    recipe_id = state["payload"]["recipe_id"]
    from src.ingestion.guided import prepare_recipe
    recipe = prepare_recipe(runtime.context, recipe_id)
    review = initialise_agent_state()
    review["session_id"] = state["session_id"]
    begin_recipe_review(review, recipe, recipe_id=recipe_id)
    update = review_update(review)
    preferences = dict(state["preferences"])
    for key in ("dietary_preferences", "excluded_ingredients"):
        names = state.get("search_criteria", {}).get(key, [])
        if names:
            preferences[key] = list(dict.fromkeys([*preferences.get(key, []), *names]))
    preferences.pop("verified_diets", None)
    verified = runtime.context.verified.get(recipe_id, {})
    if verified.get("diets"):
        preferences["verified_diets"] = verified["diets"]
    update["preferences"] = preferences
    update["phase"] = "recipe_review"
    update["recommendation_query"] = state["recommendation_query"]
    update["seen_recipe_ids"] = list(dict.fromkeys(state["seen_recipe_ids"] + [recipe_id]))
    update["conversation_history"] = state["conversation_history"] + review["conversation_history"]
    update["pending_proposal"] = None
    update["missing_ingredient_ids"] = []
    update["missing_names"] = []
    update["role_assessments"] = {}
    update["checklist_for"] = None
    update["target_servings"] = None
    update["serving_baseline"] = None
    update["recipe_enrichment"] = enrich_recipe(
        runtime.context, recipe_id, generate=settings.ENABLE_RECIPE_ENRICHMENT
    ).model_dump(mode="json")
    update["response"] = {
        "type": "recipe_preview",
        "message": "Shall we start preparing this?",
        "data": get_recipe_summary(recipe),
    }
    return update


def discovery_router(state: CookMateState) -> str:
    routes = {
        "load_home": "home_recommendations",
        "browse_recipes": "browse_catalog",
        "search_recipes": "parse_search",
        "user_message": "parse_search",
        "select_recipe": "select_recipe",
    }
    event = state["event"]
    if event not in routes:
        raise ValueError(f"Unsupported discovery event: {event}")
    return routes[event]


@cache
def build_discovery_graph() -> CompiledStateGraph:
    builder = StateGraph(DiscoveryState, context_schema=RecipeCatalog)
    nodes = {
        "home_recommendations": home_recommendations_node,
        "browse_catalog": browse_catalog_node,
        "parse_search": parse_search_node,
        "retrieve_candidates": retrieve_candidates_node,
        "rerank_candidates": rerank_candidates_node,
        "format_cards": format_cards_node,
        "select_recipe": select_recipe_node,
    }
    for name, function in nodes.items():
        builder.add_node(name, function)
    builder.add_conditional_edges(START, discovery_router)
    builder.add_edge("home_recommendations", "format_cards")
    builder.add_edge("parse_search", "retrieve_candidates")
    builder.add_edge("retrieve_candidates", "rerank_candidates")
    builder.add_edge("rerank_candidates", "format_cards")
    builder.add_node("respond", respond_node)
    for name in ("browse_catalog", "format_cards", "select_recipe"):
        builder.add_edge(name, "respond")
    builder.add_edge("respond", END)
    return builder.compile(checkpointer=False)


def discover(s: CookMateState, event: str, *, catalog: RecipeCatalog, **payload) -> DiscoveryState:
    """Run one validated discovery turn and reset the previous search outputs."""
    if s["phase"] != "discovery":
        raise ValueError("Discovery has ended for this session.")
    e, expected_phase = validate_event(s, {"event": event, "payload": payload})
    inputs = {
        **s,
        **e.model_dump(),
        "search_criteria": {},
        "candidate_recipes": [],
        "selected_ids": [],
        "recommendations": [],
        "response": None,
    }
    path = []
    for mode, data in build_discovery_graph().stream(
        inputs, context=catalog, stream_mode=["updates", "values"]
    ):
        if mode == "updates":
            path.extend(data.keys())
        else:
            result = data
    assert result["phase"] == expected_phase
    assert result["session_id"] == s["session_id"]
    assert result["response"] is not None
    logger.debug("%s → %s → %s", event, " → ".join(path), result["phase"])
    return result
