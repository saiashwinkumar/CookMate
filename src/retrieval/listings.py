"""Browse indexed source records without claiming they are approved cooking graphs."""
from dataclasses import dataclass


@dataclass
class IndexedRecipe:
    recipe_id: int | str
    point_id: int | str
    collection: str
    card: dict
    detail: dict
    document: dict


def listing(point, collection, structured):
    doc = point.payload
    rid = doc.get('pageid', doc.get('key'))
    # Wikibooks RAG payloads preserve their numeric page ID.
    rid = rid if rid is not None else doc.get('recipe_id')
    if rid is None:
        return None
    recipe = structured.get(rid)
    source = doc.get('recipe') or {}
    english = lambda value: value.get('en') if isinstance(value, dict) else value
    ingredients = []
    for item in source.get('ingredients', []):
        quantity = item.get('quantity')
        unit = item.get('unit')
        ingredients.append(' '.join(str(part) for part in (
            quantity, 'to taste' if unit == 'toTaste' else unit, english(item.get('name'))
        ) if part is not None))
    instructions = [english(step.get('text')) for step in source.get('steps', [])]
    title = doc.get('title') or doc.get('recipe_name')
    minutes = doc.get('minutes')
    names = doc.get('ingredients') or []
    if recipe:
        names = [item.name for item in recipe.ingredients]
    card = dict(recipe_id=rid, recipe_name=title, ingredients=names,
                difficulty=doc.get('difficulty'), cooking_time=f'{minutes} minutes' if minutes is not None else None,
                cuisine=doc.get('cuisine'), description=english(source.get('summary')),
                cookable=recipe is not None)
    if recipe:
        from src.tools.summary import get_recipe_summary
        card.update(get_recipe_summary(recipe), description=recipe.recipe.description, cuisine=recipe.recipe.cuisine)
    return IndexedRecipe(rid, point.id, collection, card, {
        **card, 'source': doc.get('source'), 'credit': doc.get('credit'), 'license': doc.get('license'),
        'servings': source.get('baseServings'), 'ingredients': ingredients,
        'instructions': instructions, 'text': doc.get('text') if not instructions else None,
    }, doc)


def load_listings(client, catalog):
    if catalog.exclusive:
        return  # Its loader already supplied the complete, validated active catalog.
    from src.config import settings
    offset = None
    while True:
        points, offset = client.scroll(settings.RAG_RECIPE_COLLECTION, offset=offset, limit=128,
                                       with_payload=True, with_vectors=True)
        for point in points:
            row = listing(point, settings.RAG_RECIPE_COLLECTION, catalog.recipes)
            if row:
                catalog.listings[row.recipe_id] = row
                catalog.discovery_vectors[row.recipe_id] = point.vector
                catalog.verified.setdefault(row.recipe_id, {
                    'total_minutes': point.payload.get('minutes'), 'diets': point.payload.get('diets', []),
                })
        if offset is None:
            break
