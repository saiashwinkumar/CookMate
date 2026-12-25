"""Match reviewed substitutions to actual ingredients without changing the source recipes."""

import json
from collections.abc import Mapping

from cookmate_schema import StructuredRecipe
from src.config import settings
from src.tools.summary import _recipe_key
from src.tools.validation import _validated_change
from src.utils.text import _key


def prepare_swap_labels(recipe: StructuredRecipe) -> StructuredRecipe:
    r = recipe.model_copy(deep=True)
    for item in r.ingredients:
        name = _key(item.name)
        if name == "paneer or yoghurt":
            for alias in ("paneer/yogurt", "paneer/yoghurt"):
                if alias not in item.aliases:
                    item.aliases.append(alias)
        if name == "fresh ground coconut":
            if "fresh coconut" not in item.aliases:
                item.aliases.append("fresh coconut")
    return _validated_change(r)


def prepare_substitutions(
    recipes: Mapping[int | str, StructuredRecipe], generated: StructuredRecipe | None = None
) -> tuple[dict, dict]:
    """Return labelled recipes and notes keyed by recipe ID, original and replacement."""
    prepared = dict(recipes)
    bharta_ids = [7281]
    if generated is not None and _key(generated.recipe.name or "") == "baingan bartha":
        generated_id = _recipe_key(generated)
        prepared[generated_id] = generated
        bharta_ids.append(generated_id)
    for rid in [*bharta_ids, 96874]:
        if rid in prepared:
            prepared[rid] = prepare_swap_labels(prepared[rid])

    notes = {}
    for rule in json.loads(settings.SUBSTITUTIONS_PATH.read_text(encoding="utf-8")):
        ids = rule["recipe_ids"]
        if ids == [7281]:
            ids = bharta_ids
        for rid in ids:
            if rid not in prepared:
                continue
            ingredients = prepared[rid].ingredients
            matches = [item for item in ingredients if _key(item.name) in rule["originals"]]
            if len(matches) != 1:
                continue
            existing = {_key(name) for item in ingredients for name in [item.name, *item.aliases]}
            for replacement in rule["replacements"]:
                if _key(replacement) not in existing:
                    notes[rid, matches[0].name.casefold(), replacement.casefold()] = rule["note"]
    return prepared, notes
