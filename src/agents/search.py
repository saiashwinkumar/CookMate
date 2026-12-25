"""Translate a natural-language search into explicit constraints."""

import ollama

from src.config import settings
from src.prompts.search import SEARCH_CRITERIA
from src.schemas.search import RecipeSearchCriteria


def parse_search(text: str) -> RecipeSearchCriteria:
    reply = ollama.chat(
        model=settings.LLM_MODEL,
        think=settings.LLM_THINK,
        stream=False,
        format=RecipeSearchCriteria.model_json_schema(),
        options=settings.SEARCH_OPTIONS,
        messages=[
            {"role": "system", "content": SEARCH_CRITERIA},
            {"role": "user", "content": text},
        ],
    )
    return RecipeSearchCriteria.model_validate_json(reply["message"]["content"])
