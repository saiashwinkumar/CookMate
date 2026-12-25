"""Summarise recipe fields and compute a stable local identity."""

import re
from uuid import NAMESPACE_URL, uuid5

from cookmate_schema import StructuredRecipe


def get_recipe_summary(recipe: StructuredRecipe) -> dict:
    """Only the fields shown before the user decides to review a recipe."""
    info = recipe.recipe
    cooking_time = getattr(info, "cooking_time", None)
    if cooking_time is None:
        # Some earlier extractions kept a labelled time in the recipe notes.
        for note in info.remarks:
            match = re.fullmatch(r"(?:(?:cook(?:ing)?|total)\s+)?time\s*:\s*(.+)", note, re.I)
            if match:
                cooking_time = match[1].strip()
                break
    return {
        "recipe_name": info.name,
        "ingredients": [item.name for item in recipe.ingredients],
        "servings": info.servings,
        "difficulty": info.difficulty,
        "cooking_time": cooking_time,
    }


def _recipe_key(recipe: StructuredRecipe) -> str:
    # A stable local ID also works for generated recipes without a source revision.
    return uuid5(NAMESPACE_URL, recipe.model_dump_json()).hex
