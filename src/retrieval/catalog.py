"""Join extracted recipes to their source revisions and filter by verified constraints."""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from cookmate_schema import StructuredRecipe
from src.config import settings
from src.ingestion.extraction import load_structured_recipes
from src.retrieval.embeddings import prepare_chunks
from src.schemas.modifications import AdaptationObjective
from src.schemas.search import RecipeSearchCriteria
from src.tools.substitutions import prepare_substitutions


@dataclass
class RecipeCatalog:
    """Shared graph inputs kept out of serializable session state."""

    recipes: dict[int | str, StructuredRecipe]
    vectors: dict[int | str, np.ndarray] = field(default_factory=dict)
    verified: dict[int | str, dict] = field(default_factory=dict)
    reviewed_swaps: dict[tuple[int | str, str, str], str] = field(default_factory=dict)
    client: QdrantClient | None = None

    listings: dict = field(default_factory=dict)
    discovery_vectors: dict = field(default_factory=dict)
    guided_cache: Path | None = None
    recipe_collection: str | None = None
    catalog_id: str | None = None
    exclusive: bool = False
    cooking_methods: dict[int | str, list[StructuredRecipe]] = field(default_factory=dict)

    def discovery_cards(self):
        if self.listings:
            return {rid: row.card for rid, row in self.listings.items()}
        from src.tools.summary import get_recipe_summary
        return {rid: {**get_recipe_summary(recipe), 'recipe_id': rid,
                      'description': recipe.recipe.description, 'cuisine': recipe.recipe.cuisine,
                      'cookable': True} for rid, recipe in self.recipes.items()}

    def fits_time(self, recipe_id: int | str, minutes: int | None) -> bool:
        total = self.verified.get(recipe_id, {}).get("total_minutes")
        return minutes is None or (total is not None and total <= minutes)

    def eligible(self, recipe_id: int | str, criteria: RecipeSearchCriteria) -> bool:
        """Require explicit evidence for dietary, time and exclusion filters."""
        meta = self.verified.get(recipe_id, {})
        difficulty = (self.listings[recipe_id].card['difficulty'] if self.listings
                      else self.recipes[recipe_id].recipe.difficulty)

        def labels(values):
            return {value.casefold() for value in values}

        return (
            self.fits_time(recipe_id, criteria.max_duration_minutes)
            and labels(criteria.dietary_preferences) <= labels(meta.get("diets", []))
            and labels(criteria.excluded_ingredients) <= labels(meta.get("free_from", []))
            and (
                not criteria.difficulty
                or (difficulty or "").lower() == criteria.difficulty
            )
        )


def match_revisions(
    chunks: Iterable[dict], recipes: Iterable[StructuredRecipe]
) -> dict[int | str, StructuredRecipe]:
    """Map page IDs to extracted recipes with the same non-null source revision."""
    by_revision = {
        str(r.metadata.revision_id): r for r in recipes if r.metadata.revision_id is not None
    }
    return {
        chunk["id"]: by_revision[str(chunk["revision_id"])]
        for chunk in chunks
        if str(chunk["revision_id"]) in by_revision
    }


def build_catalog(
    chunks: Sequence[dict],
    embeddings: Iterable[Sequence[float]],
    recipes: Iterable[StructuredRecipe],
    *,
    client: QdrantClient | None = None,
    verified: dict | None = None,
    generated: StructuredRecipe | None = None,
) -> RecipeCatalog:
    """Keep the indexed page order and select only revisions that were extracted."""
    vectors = {
        chunk["id"]: np.asarray(vector, dtype=np.float32)
        for chunk, vector in zip(chunks, embeddings, strict=True)
    }
    selected = match_revisions(chunks, recipes)
    if not selected:
        raise ValueError("No extracted recipe matches the indexed revisions.")
    prepared, notes = prepare_substitutions(selected, generated)
    return RecipeCatalog(
        recipes={rid: prepared[rid] for rid in selected},
        vectors=vectors,
        verified=verified or {},
        reviewed_swaps=notes,
        client=client,
    )


def load_legacy_catalog(client: QdrantClient, *, verified: dict | None = None, include_references=False) -> RecipeCatalog:
    """Recreate the notebook catalog from saved documents, extractions and indexed vectors."""
    documents = json.loads(settings.PROCESSED_RECIPES_PATH.read_text(encoding="utf-8"))
    chunks = prepare_chunks(documents)
    points = client.retrieve(
        collection_name=settings.RECIPE_COLLECTION,
        ids=[chunk["id"] for chunk in chunks],
        with_payload=False,
        with_vectors=True,
    )
    vectors = {point.id: point.vector for point in points}
    missing = [c["id"] for c in chunks if c["id"] not in vectors]
    if missing:
        raise ValueError(f"Missing indexed vectors for page IDs {missing}.")
    recipes, generated = load_structured_recipes()
    catalog = build_catalog(
        chunks,
        [vectors[c["id"]] for c in chunks],
        recipes,
        generated=generated,
        verified=verified,
        client=client,
    )

    if include_references:
        catalog.guided_cache = settings.GUIDED_RECIPE_CACHE
        from src.retrieval.listings import load_listings
        if client.collection_exists((catalog.recipe_collection or settings.RAG_RECIPE_COLLECTION)):
            load_listings(client, catalog)
    return catalog


def load_catalog(client: QdrantClient, *, verified=None, include_references=False):
    """The application never falls back to previous recipe datasets."""
    if settings.ACTIVE_RECIPE_CATALOG != 'india_200':
        raise ValueError('Unsupported active recipe catalog.')
    from src.retrieval.india import load_india_catalog
    return load_india_catalog(client)


def _adaptation_terms(text: str) -> set[str]:
    """Ignore common request words when comparing culinary content."""
    from src.utils.text import _words

    common = {
        "about",
        "alternative",
        "also",
        "available",
        "better",
        "change",
        "cook",
        "cooking",
        "could",
        "current",
        "dish",
        "different",
        "equipment",
        "fresh",
        "from",
        "have",
        "ingredient",
        "instead",
        "into",
        "make",
        "method",
        "minute",
        "missing",
        "much",
        "need",
        "omit",
        "only",
        "option",
        "other",
        "recipe",
        "remove",
        "replace",
        "same",
        "should",
        "some",
        "style",
        "substitute",
        "swap",
        "than",
        "that",
        "them",
        "then",
        "this",
        "their",
        "time",
        "using",
        "variation",
        "want",
        "what",
        "when",
        "with",
        "without",
        "would",
    }
    return {
        word.rstrip("s")
        for word in _words(text)
        if len(word) >= 3 and word.rstrip("s") not in common
    }


def adaptation_evidence(
    catalog: RecipeCatalog,
    recipe_id: int | str,
    recipe: StructuredRecipe,
    request: str,
    *,
    objective: AdaptationObjective | None = None,
) -> list[dict]:
    """Find evidence for a planned goal, with no vector search for routine edits."""
    import httpx
    import ollama
    from qdrant_client.http.exceptions import (
        ResponseHandlingException,
        UnexpectedResponse,
    )

    from src.retrieval.qdrant import search
    from src.tools.ingredients import _mentions, _name_index

    title = recipe.recipe.name or ""
    index = _name_index(recipe)
    focus = " ".join(objective.focus) if objective else ""
    target_items = [recipe.ingredients[n] for n in sorted(_mentions(index, f"{request} {focus}"))]
    ingredient_ids = {item.ingredient_id for item in target_items if item.ingredient_id is not None}
    step_ids = set(objective.step_ids) if objective else set()
    actions = [
        step.action
        for step in recipe.instructions
        if step.step_id in step_ids or ingredient_ids.intersection(step.ingredient_ids or [])
    ]
    question = (objective.lookup_question or objective.goal) if objective else request
    method = (
        " ".join(filter(None, (objective.current_method, objective.proposed_method)))
        if objective
        else ""
    )
    specific = _adaptation_terms(
        f"{focus} {method} {question} {' '.join(item.name for item in target_items)}"
    )
    dish = _adaptation_terms(title)
    step_terms = _adaptation_terms(" ".join(actions))
    evidence: list[dict] = []
    seen = set()

    def include(kind, name, text, **metadata):
        key = (metadata.get("source"), name, text[:950])
        if key not in seen:
            seen.add(key)
            evidence.append(
                {
                    "number": len(evidence) + 1,
                    "kind": kind,
                    "title": name,
                    "text": text[:950],
                    **metadata,
                }
            )

    for (rid, original, replacement), note in catalog.reviewed_swaps.items():
        if (
            rid == recipe_id
            and any(item.name.casefold() == original for item in target_items)
            and (replacement in request.casefold() or replacement in focus.casefold())
        ):
            include(
                "reviewed", f"{original} → {replacement}", f"{original} → {replacement}. {note}"
            )
            if len(evidence) == 2:
                break

    if objective is None or objective.lookup == "none":
        return evidence

    def relevant(name: str, text: str, *, comparable: bool) -> bool:
        title_terms = _adaptation_terms(name)
        terms = title_terms | _adaptation_terms(text)
        anchors = specific & terms
        if not anchors:
            return False
        same_dish = bool(dish & title_terms)
        corroboration = (step_terms | dish) & terms
        if comparable:
            # A generic title match or a shared ingredient by itself says little about this use.
            return (same_dish and bool(anchors - dish)) or (
                len(anchors) >= 2 and bool(corroboration - anchors)
            )
        return bool(anchors & title_terms) or len(anchors) >= 2 or bool(corroboration - anchors)

    if objective.lookup in {"recipes", "both"}:
        comparable = []
        for rid, other in catalog.recipes.items():
            if rid == recipe_id or (
                recipe.metadata.revision_id is not None and other.metadata == recipe.metadata
            ):
                continue
            name = other.recipe.name or "Untitled recipe"
            text = (
                f"Servings: {other.recipe.servings or 'unknown'}. "
                + "; ".join(
                    " ".join(filter(None, (item.quantity, item.unit, item.name)))
                    for item in other.ingredients
                )
                + ". "
                + " ".join(step.action for step in other.instructions)
            )
            if relevant(name, text, comparable=True):
                comparable.append((len(specific & _adaptation_terms(text)), name, text, other))
        for _, name, text, other in sorted(comparable, key=lambda row: row[0], reverse=True)[:2]:
            include(
                "catalog",
                name,
                text,
                source=other.metadata.source,
                revision_id=other.metadata.revision_id,
            )

    if catalog.client is None:
        return evidence
    query = f"{title}. {question[:300]}. {focus[:180]}. {method[:140]}. {' '.join(actions)[:260]}"
    collections = {
        "both": [settings.CULINARY_COLLECTION, (catalog.recipe_collection or settings.RAG_RECIPE_COLLECTION)],
        "culinary": [settings.CULINARY_COLLECTION],
        "recipes": [(catalog.recipe_collection or settings.RAG_RECIPE_COLLECTION)],
    }
    for collection in collections[objective.lookup]:
        comparable = collection == (catalog.recipe_collection or settings.RAG_RECIPE_COLLECTION)
        try:
            hits = search(catalog.client, collection, query, k=settings.RETRIEVAL_TOP_K)
        except (
            ConnectionError,
            httpx.HTTPError,
            ollama.ResponseError,
            ResponseHandlingException,
            UnexpectedResponse,
            ValueError,
        ):
            continue
        count = 0
        for hit in hits:
            row = hit.payload or {}
            name, text = row.get("title"), row.get("text")
            if (
                not name
                or not text
                or (
                    comparable
                    and (
                        row.get("pageid") == recipe_id
                        or recipe.metadata.revision_id is not None
                        and row.get("revision_id") == recipe.metadata.revision_id
                    )
                )
            ):
                continue
            if not relevant(name, text[:950], comparable=comparable):
                continue
            before = len(evidence)
            include(
                row.get("kind", "recipe"),
                name,
                text,
                **{
                    k: row[k]
                    for k in (
                        "source",
                        "key",
                        "license",
                        "credit",
                        "application",
                        "limitations",
                        "revision_id",
                    )
                    if k in row
                },
            )
            count += len(evidence) - before
            if count == 2:
                break
    return evidence


def enrichment_evidence(
    catalog: RecipeCatalog, recipe_id: int | str, recipe: StructuredRecipe
) -> list[dict]:
    """Return comparable batches and relevant culinary context for enrichment."""
    from src.utils.text import _words

    def ingredient_names(item: StructuredRecipe) -> set[str]:
        return {ingredient.name.casefold() for ingredient in item.ingredients}

    names = ingredient_names(recipe)
    title = set(_words(recipe.recipe.name or "")) - {"with", "and", "the", "style"}
    candidates = []
    for other_id, other in catalog.recipes.items():
        if other_id == recipe_id or (
            recipe.metadata.revision_id is not None and other.metadata == recipe.metadata
        ):
            continue
        overlap = names & ingredient_names(other)
        title_overlap = title & set(_words(other.recipe.name or ""))
        if (title_overlap and overlap) or len(overlap) >= 3:
            candidates.append((bool(title_overlap), len(overlap), other))

    evidence = [
        {
            "kind": "comparable_recipe",
            "title": other.recipe.name or "Untitled recipe",
            "source": other.metadata.source,
            "revision_id": other.metadata.revision_id,
            "text": (
                f"Stated servings: {other.recipe.servings or 'unknown'}. "
                + "; ".join(
                    " ".join(filter(None, (i.quantity, i.unit, i.name))) for i in other.ingredients
                )[:650]
                + ". "
                + " ".join(step.action for step in other.instructions)[:450]
            ),
        }
        for _, _, other in sorted(candidates, key=lambda row: row[:2], reverse=True)[:2]
    ]
    if catalog.client is not None:
        import httpx
        import ollama
        from qdrant_client.http.exceptions import (
            ResponseHandlingException,
            UnexpectedResponse,
        )

        from src.retrieval.qdrant import search

        query = (
            f"{recipe.recipe.name or ''}. Practical cooking cues, heat and technique for "
            + " ".join(step.action for step in recipe.instructions)[:600]
        )
        try:
            hits = search(catalog.client, settings.CULINARY_COLLECTION, query, k=3)
        except (
            ConnectionError,
            httpx.HTTPError,
            ollama.ResponseError,
            ResponseHandlingException,
            UnexpectedResponse,
            ValueError,
        ):
            # The indexed collection or the local embedding service may be unavailable.
            hits = []
        for hit in hits:
            row = hit.payload
            evidence.append(
                {
                    **{
                        key: row[key]
                        for key in ("kind", "title", "source", "credit", "license")
                        if key in row
                    },
                    "text": row["text"][:1000],
                }
            )
    return [{"number": i, **entry} for i, entry in enumerate(evidence, 1)]
