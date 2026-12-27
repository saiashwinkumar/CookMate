"""Recipe-local ingredient resolution, equipment and dependent step analysis."""

import re
from collections import defaultdict

from pydantic import BaseModel

from cookmate_schema import RecipeIngredient, StructuredRecipe
from src.utils.text import _forms, _key, _words


def _name_index(recipe, *, include_fragments=True):
    """Build a phrase → ingredient positions index from this recipe only."""
    names, variants, short = defaultdict(set), defaultdict(set), defaultdict(set)
    connective = {"a", "an", "and", "for", "in", "of", "on", "or", "the", "to", "with"}
    for pos, item in enumerate(recipe.ingredients):
        preparation = set(_words(item.preparation_state or ""))
        for name in (item.name, *item.aliases):
            parts = re.split(r"[()/]|\bor\b", name, flags=re.I)
            for phrase in filter(None, map(_words, [name, *parts])):
                names[phrase].add(pos)
                for form in _forms(phrase):
                    variants[form].add(pos)
            if not include_fragments:
                continue
            for part in parts:
                tokens = _words(part)
                for start in range(len(tokens)):
                    for end in range(start + 1, len(tokens) + 1):
                        fragment = tokens[start:end]
                        if not set(fragment) <= preparation | connective:
                            for form in _forms(fragment):
                                short[form].add(pos)
    return {**short, **variants, **names}


def _lookup(index, phrase):
    for form in _forms(phrase):
        if form in index:
            return index[form]
    return set()


def _ingredient(
    recipe: StructuredRecipe, ingredient: str | int | RecipeIngredient
) -> RecipeIngredient:
    if isinstance(ingredient, BaseModel):
        item = RecipeIngredient.model_validate(ingredient.model_dump())
        ingredient = item.ingredient_id or item.name
    if type(ingredient) is int:
        matches = [i for i in recipe.ingredients if i.ingredient_id == ingredient]
    elif isinstance(ingredient, str) and ingredient.strip():
        matches = [i for i in recipe.ingredients if _key(i.name) == _key(ingredient)]
        if not matches:
            positions = _lookup(_name_index(recipe), _words(ingredient))
            matches = [recipe.ingredients[i] for i in sorted(positions)]
    else:
        raise ValueError("Specify an ingredient name or ID.")
    if not matches:
        raise ValueError(f"Unknown ingredient {ingredient!r}.")
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous ingredient {ingredient!r}. Matches: {[i.name for i in matches]}"
        )
    return matches[0]


def _mentions(index, text):
    """Consume the longest phrase at each position. Do not guess between tied matches."""
    words = _words(text or "")
    width = max(map(len, index), default=0)
    found = set()
    start = 0
    while start < len(words):
        for end in range(min(start + width, len(words)), start, -1):
            positions = _lookup(index, words[start:end])
            if positions:
                if len(positions) == 1:
                    found.update(positions)
                start = end
                break
        else:
            start += 1
    return found


def get_required_equipment(recipe: StructuredRecipe) -> list[str]:
    """List required equipment in source order."""
    recipe = StructuredRecipe.from_recipe(recipe)
    required = {}
    for tool in recipe.equipment:
        if tool.necessity == "required":
            required.setdefault(_key(tool.name), tool.name)
    return list(required.values())


def _step_mentions(recipe, index):
    """Textual hints from actions and linked completion indicators, indexed by step."""
    hints = {step.step_id: _mentions(index, ' '.join([
        step.action, *step.monitoring_checks, *step.conditional_corrections, *step.tips,
    ])) for step in recipe.instructions}
    for condition in recipe.cooking_conditions:
        if condition.step_id is not None:
            hints[condition.step_id].update(_mentions(index, condition.completion_indicator))
    return hints


def get_affected_steps(recipe: StructuredRecipe, ingredient: str | int | RecipeIngredient) -> dict:
    """Resolve direct references first, then follow every outgoing dependency edge."""
    recipe = StructuredRecipe.from_recipe(recipe)
    item = _ingredient(recipe, ingredient)
    pos = next(n for n, obj in enumerate(recipe.ingredients) if obj is item)
    index = _name_index(recipe)
    hints = _step_mentions(recipe, index)
    direct, review = set(), set()
    for step in recipe.instructions:
        mentioned = pos in hints[step.step_id]
        if step.ingredient_ids is None:
            if mentioned:
                direct.add(step.step_id)
        elif item.ingredient_id in step.ingredient_ids:
            direct.add(step.step_id)
        elif mentioned:
            review.add(step.step_id)

    children = defaultdict(list)
    for edge in recipe.to_process_graph()["edges"]:
        children[edge["source"]].append(edge["target"])
    affected = direct.copy()
    pending = list(direct)
    while pending:
        for child in children[pending.pop()]:
            if child not in affected:
                affected.add(child)
                pending.append(child)

    def ordered(ids):
        return [s.step_id for s in recipe.instructions if s.step_id in ids]

    return {
        "direct_step_ids": ordered(direct),
        "downstream_step_ids": ordered(affected - direct),
        "affected_step_ids": ordered(affected),
        "review_step_ids": ordered(review),
        "cooking_conditions": [
            c.model_dump() for c in recipe.cooking_conditions if c.step_id in affected
        ],
        "recipe_wide_conditions": [
            c.model_dump()
            for c in recipe.cooking_conditions
            if c.step_id is None and pos in _mentions(index, c.completion_indicator)
        ],
    }


def ingredient_groups(recipe, reviewed_swaps=None):
    """Group source-declared options; never infer a culinary substitution in React."""
    groups = {name: [] for name in ('essential', 'substitutable', 'optional')}
    for item in recipe.ingredients:
        text = ' '.join(filter(None, (item.name, item.preparation_state)))
        options = []
        for match in re.finditer(r'\bor\b\s+(?:replace with\s+)?([^(),;]+)', text, re.I):
            option = match.group(1).strip(' -–')
            if not option or re.match(r'^(?:as\b|add\b|if\b|to\b|for\b|more\b|less\b|blend\b|grind\b|fresh\b|frozen\b|chopped\b|sliced\b|pureed\b|optional\b)', option, re.I):
                continue
            options.append('Source option: ' + option + '. Follow the source quantities and method.')
        options.extend(f'Approved alternative: {replacement}. {note}' for (name, replacement), note in (reviewed_swaps or {}).items()
                       if name == item.name.casefold())
        category = 'optional' if item.optionality is True else 'substitutable' if options else 'essential'
        groups[category].append({'ingredient_id': item.ingredient_id, 'remarks': list(dict.fromkeys(options))})
    return groups
