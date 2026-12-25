"""Structured search criteria extracted from the discovery request."""

from typing import Literal

from pydantic import Field

from src.schemas.events import Count, Payload, Text


class RecipeSearchCriteria(Payload):
    cuisine: list[Text] = Field(default_factory=list)
    dietary_preferences: list[Text] = Field(default_factory=list)
    preferred_ingredients: list[Text] = Field(default_factory=list)
    excluded_ingredients: list[Text] = Field(default_factory=list)
    max_duration_minutes: Count | None = None
    difficulty: Literal["easy", "medium", "hard"] | None = None
    flavour_preferences: list[Text] = Field(default_factory=list)
    semantic_query: Text
