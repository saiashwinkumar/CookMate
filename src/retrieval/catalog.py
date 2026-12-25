"""Join extracted recipes to their source revisions and filter by verified constraints."""

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from qdrant_client import QdrantClient

from cookmate_schema import StructuredRecipe
from src.config import settings
from src.ingestion.extraction import load_structured_recipes
from src.retrieval.embeddings import prepare_chunks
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

    def fits_time(self, recipe_id: int | str, minutes: int | None) -> bool:
        total = self.verified.get(recipe_id, {}).get("total_minutes")
        return minutes is None or (total is not None and total <= minutes)

    def eligible(self, recipe_id: int | str, criteria: RecipeSearchCriteria) -> bool:
        """Require explicit evidence for dietary, time and exclusion filters."""
        meta = self.verified.get(recipe_id, {})

        def labels(values):
            return {value.casefold() for value in values}

        return (
            self.fits_time(recipe_id, criteria.max_duration_minutes)
            and labels(criteria.dietary_preferences) <= labels(meta.get("diets", []))
            and labels(criteria.excluded_ingredients) <= labels(meta.get("free_from", []))
            and (
                not criteria.difficulty
                or (self.recipes[recipe_id].recipe.difficulty or "").lower() == criteria.difficulty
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


def load_catalog(client: QdrantClient, *, verified: dict | None = None) -> RecipeCatalog:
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
    return build_catalog(
        chunks,
        [vectors[c["id"]] for c in chunks],
        recipes,
        generated=generated,
        verified=verified,
        client=client,
    )


def adaptation_evidence(
    catalog: RecipeCatalog,
    recipe_id: int | str,
    recipe: StructuredRecipe,
    request: str,
    *,
    deeper: bool = False,
) -> list[dict]:
    """Find nearby variations and relevant culinary references for this specific edit."""
    import re

    from src.retrieval.qdrant import search
    from src.tools.ingredients import _mentions, _name_index
    from src.utils.text import _words

    index = _name_index(recipe)
    items = [recipe.ingredients[n] for n in sorted(_mentions(index, request))]
    ids = {i.ingredient_id for i in items if i.ingredient_id}
    actions = [s.action for s in recipe.instructions if ids.intersection(s.ingredient_ids or [])]
    title = recipe.recipe.name or ""

    def tokens(t):
        return {w.rstrip("s") for w in _words(t) if len(w) >= 4}

    stops = {
        "with",
        "without",
        "south",
        "north",
        "indian",
        "recipe",
        "style",
        "fresh",
        "chopped",
        "ground",
        "medium",
        "small",
        "leaf",
        "leave",
        "some",
        "then",
        "until",
        "have",
        "don't",
        "from",
        "them",
        "minute",
        "that",
        "this",
        "into",
        "cooking",
        "cook",
        "instead",
        "replace",
        "substitute",
        "make",
        "only",
        "missing",
        "ingredient",
        "want",
        "change",
        "what",
        "available",
        "would",
        "need",
        "also",
        "omit",
        "remove",
        "dish",
        "their",
        "using",
        "like",
        "could",
        "should",
        "salt",
        "taste",
    }
    dish = tokens(title) - stops
    targets = tokens(" ".join([request, *[i.name for i in items]])) - stops
    method = tokens(" ".join(actions)) - stops - targets
    evidence = []

    def include(kind, name, text, **meta):
        evidence.append(
            {"number": len(evidence) + 1, "kind": kind, "title": name, "text": text[:620], **meta}
        )

    for (rid, original, replacement), note in catalog.reviewed_swaps.items():
        if (
            rid == recipe_id
            and any(i.name.casefold() == original for i in items)
            and (
                replacement in request.casefold()
                or re.search(r"\b(?:replacement|substitute|alternative|swap)\b", request, re.I)
            )
        ):
            include(
                "reviewed", f"{original} → {replacement}", f"{original} → {replacement}. {note}"
            )
            if len(evidence) >= 3:
                break
    others = [
        (len(dish & tokens(other.recipe.name or "")), other)
        for rid, other in catalog.recipes.items()
        if rid != recipe_id
    ]
    for overlap, other in sorted(others, key=lambda t: -t[0])[:2]:
        if overlap:
            include(
                "catalog",
                other.recipe.name,
                ", ".join(i.name for i in other.ingredients)
                + ". "
                + " ".join(s.action for s in other.instructions),
                source=other.metadata.source,
                revision_id=other.metadata.revision_id,
            )

    alternate = bool(
        re.search(
            r"\b(?:variation|instead|replace|substitute|swap|alternative|without)\b", request, re.I
        )
    )
    if catalog.client is None or not (
        deeper
        or alternate
        or re.search(
            r"\b(?:technique|thicken|bind|rise|equipment|oven|bake|steam|fry|batter|texture|double|triple)\b",
            request,
            re.I,
        )
    ):
        return evidence
    query = f"{title}. {request[:300]}. {' '.join(actions)[:190]} Ingredient function and compatible alternatives."
    collections = [settings.CULINARY_COLLECTION]
    if alternate or deeper:
        collections.append(settings.RAG_RECIPE_COLLECTION)
    for collection in collections:
        count = 0
        for hit in search(catalog.client, collection, query, k=settings.RETRIEVAL_TOP_K):
            row = hit.payload
            text = row["text"][:620]
            words = tokens(row["title"] + " " + text)
            same_dish = bool(dish & tokens(row["title"]))
            if collection == settings.RAG_RECIPE_COLLECTION:
                if row.get("pageid") == recipe_id or not same_dish:
                    continue
            elif not (
                targets & words
                and (
                    method & words
                    or dish & words
                    or targets & tokens(row["title"])
                    or len(targets & words) >= 2
                )
            ):
                continue
            include(
                row.get("kind", "recipe"),
                row["title"],
                text,
                **{
                    k: row[k]
                    for k in ("source", "key", "license", "credit", "application", "limitations")
                    if k in row
                },
            )
            count += 1
            if count == 2:
                break
    return evidence
