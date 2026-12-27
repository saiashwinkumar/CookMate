"""Prepare one indexed source for the existing cooking workflow, without re-indexing."""
from hashlib import sha256
import json
import logging

import httpx
import ollama
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from cookmate_schema import (
    RECIPE_EXTRACTION_VERSION, RecipeDetails, RecipeIngredient, RecipeInstruction,
    RecipeMetadata, StructuredRecipe,
)
from src.ingestion.extraction import extract_recipe
from src.tools.validation import validate_modified_recipe

logger = logging.getLogger(__name__)
CONVERTER_VERSION = 'guided-1'
_locks = [Lock() for _ in range(64)]
_UNITS = {'toTaste': None, 'ml': 'mL', 'l': 'L'}


class RecipePreparationError(ValueError):
    """A source could not be prepared; keep the confirmed session unchanged."""


def unitools_recipe(doc):
    """Copy supplied English records. Steps retain their source order and full text."""
    source = doc['recipe']
    ingredients = []
    for position, item in enumerate(source['ingredients'], 1):
        amount, unit = item.get('quantity'), item.get('unit')
        quantity = 'to taste' if unit == 'toTaste' else str(amount) if amount is not None else None
        if isinstance(amount, float) and amount.is_integer():
            quantity = str(int(amount))
        ingredients.append(RecipeIngredient(
            ingredient_id=position, name=item['name']['en'], aliases=[], quantity=quantity,
            unit=_UNITS.get(unit, unit), preparation_state=(item.get('note') or {}).get('en'),
            optionality=None, scaling=item.get('scaling', 'linear'),
        ))
    instructions = [RecipeInstruction(
        step_id=position, action=step['text']['en'], ingredient_ids=None,
        duration=f"{step['minutes']} minutes" if step.get('minutes') is not None else None,
        dependencies=[position - 1] if position > 1 else [],
    ) for position, step in enumerate(source['steps'], 1)]
    servings = source.get('baseServings')
    return StructuredRecipe(
        recipe=RecipeDetails(name=source['name']['en'], cuisine=doc.get('cuisine'),
            description=(source.get('summary') or {}).get('en'),
            servings=str(servings) if servings is not None else None,
            difficulty=source.get('difficulty'),
            cooking_time=f"{doc['minutes']} minutes" if doc.get('minutes') is not None else None,
            remarks=['Instructions follow the source order; parallel activities remain in their source steps.'] +
                (['Use the source serving count: some ingredient quantities have special scaling rules that cannot be resized automatically.']
                 if any(item.scaling == 'damped' for item in ingredients) else [])),
        ingredients=ingredients, instructions=instructions, equipment=[], cooking_conditions=[],
        metadata=RecipeMetadata(source=doc['source'], revision_id=str(doc.get('version', 'unknown')),
                                extraction_version=CONVERTER_VERSION),
    )


def validate_ready(recipe):
    # Revalidate cached/in-place models as well as new conversions.
    recipe = StructuredRecipe.model_validate(recipe.model_dump(mode='json'))
    if not recipe.ingredients or not recipe.instructions:
        raise ValueError('A cooking recipe needs ingredients and instructions.')
    report = validate_modified_recipe(recipe)
    if not report['valid']:
        raise ValueError('Recipe quantities or structure could not be validated.')
    ids = {item.ingredient_id for item in recipe.ingredients if item.ingredient_id is not None}
    # Old source extractions may omit ingredient IDs. Assign deterministic IDs
    # without changing explicitly supplied IDs or procedural links.
    for item in recipe.ingredients:
        if item.ingredient_id is None:
            item.ingredient_id = max(ids, default=0) + 1
            ids.add(item.ingredient_id)
    return StructuredRecipe.model_validate(recipe.model_dump(mode='json'))


def prepare_recipe(catalog, recipe_id):
    """Share a validated conversion across sessions; source revisions invalidate the cache."""
    if recipe_id in catalog.recipes:
        return catalog.recipes[recipe_id]
    if catalog.exclusive:
        raise RecipePreparationError('This recipe is not ready in the active Indian catalog. Choose a recipe from Browse.')
    row = catalog.listings.get(recipe_id)
    if row is None:
        raise RecipePreparationError('Recipe not found. Choose a recipe from Browse.')
    document = row.document
    fingerprint = sha256(json.dumps({
        'id': recipe_id, 'document': document, 'converter': CONVERTER_VERSION,
        'schema': RECIPE_EXTRACTION_VERSION,
    }, sort_keys=True).encode()).hexdigest()
    with _locks[int(fingerprint[:8], 16) % len(_locks)]:
        if recipe_id in catalog.recipes:
            return catalog.recipes[recipe_id]
        path = Path(catalog.guided_cache) / (fingerprint + '.json') if catalog.guided_cache else None
        recipe = None
        if path and path.exists():
            try:
                recipe = validate_ready(StructuredRecipe.model_validate_json(path.read_text()))
            except (ValueError, OSError):
                logger.warning('Invalid guided recipe cache; preparing from the saved source.')
        if recipe is None:
            try:
                if document.get('recipe'):
                    recipe = validate_ready(unitools_recipe(document))
                else:
                    recipe = validate_ready(extract_recipe({
                        **document, 'recipe_name': document.get('title'),
                    }, max_attempts=1, ingestion=False))
            except (ValueError, KeyError, TypeError) as exc:
                raise RecipePreparationError('I could not turn this source into a complete cooking recipe. '
                                 'Your session is unchanged. You can read the source or try preparing it again.') from exc
            except (ConnectionError, httpx.HTTPError, ollama.ResponseError) as exc:
                raise RecipePreparationError('Recipe preparation is temporarily unavailable. Your session is unchanged. '
                                 'You can read the source or try again when the model service is available.') from exc
            if path:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with NamedTemporaryFile('w', dir=path.parent, delete=False) as output:
                        output.write(recipe.model_dump_json())
                        temporary = Path(output.name)
                    temporary.replace(path)
                except OSError:
                    logger.warning('Guided recipe cache could not be saved; the prepared recipe is available in this process.')
        catalog.recipes = {**catalog.recipes, recipe_id: recipe}
        row.card['cookable'] = True
        row.detail['cookable'] = True
        return recipe
