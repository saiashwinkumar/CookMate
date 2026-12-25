"""Answer a recipe query using numbered sources and extract the suggested dish."""

from collections.abc import Mapping, Sequence

from src.llm.client import chat
from qdrant_client import models

from cookmate_schema import StructuredRecipe
from src.config import settings
from src.ingestion.extraction import extract_recipe
from src.prompts.generation import ANSWER_RECIPE, recipe_question


def generate_answer(query: str, hits: Sequence[models.ScoredPoint]) -> Mapping:
    """Generate a response using only the first retrieved sources."""
    return chat(
        task="recipe_answer",
        messages=[
            {"role": "system", "content": ANSWER_RECIPE},
            {"role": "user", "content": recipe_question(query, hits[: settings.RAG_SOURCE_COUNT])},
        ],
        think=settings.LLM_THINK,
        options=settings.GENERATION_OPTIONS,
    )


def extract_suggestions(
    hits: Sequence[models.ScoredPoint], response: Mapping
) -> tuple[list[StructuredRecipe], StructuredRecipe]:
    """Extract the cited documents and generated text with distinct provenance."""
    text = response["message"]["content"]
    model = response.get("model") or settings.LLM_MODEL
    recipes = [extract_recipe(hit.payload) for hit in hits[: settings.RAG_SOURCE_COUNT]]
    return recipes, extract_recipe(text, source=f"LLM:{model}")
