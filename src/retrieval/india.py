"""Load the exclusive validated Indian catalog; startup performs no ingestion."""
import logging
import re

import numpy as np

from cookmate_schema import StructuredRecipe
from src.config import settings
from src.ingestion.guided import validate_ready
from src.ingestion.india import read_manifest, VERSION
from src.retrieval.listings import IndexedRecipe
from src.tools.summary import get_recipe_summary

logger = logging.getLogger(__name__)


def load_india_catalog(client):
    from src.retrieval.catalog import RecipeCatalog
    manifest = {row['id']: row for row in read_manifest()}
    catalog = RecipeCatalog(recipes={}, client=client, recipe_collection=settings.INDIA_RECIPE_COLLECTION,
                            exclusive=True, catalog_id='india_200')
    if not client.collection_exists(settings.INDIA_RECIPE_COLLECTION):
        raise RuntimeError('Indian catalog is not indexed. Run python -m src.ingestion.india first.')
    offset = None
    while True:
        points, offset = client.scroll(settings.INDIA_RECIPE_COLLECTION, offset=offset, limit=128,
                                       with_payload=True, with_vectors=True)
        for point in points:
            row = manifest.get(point.id)
            data = point.payload or {}
            if row is None or not data.get('ready') or data.get('catalog_id') != 'india_200':
                continue
            if data.get('embedding_model') != settings.EMBEDDING_MODEL or data.get('revision_id') != row['revision_id']:
                raise ValueError('Indian catalog embedding/source revision mismatch. Run ingestion again.')
            if data.get('conversion_version') != VERSION:
                raise ValueError('Indian catalog converter changed. Run ingestion again.')
            recipe = validate_ready(StructuredRecipe.model_validate(data['structured_recipe']))
            if recipe.metadata.source != row['url'] or recipe.metadata.revision_id != row['revision_id']:
                raise ValueError('Broken Indian recipe source mapping: '+point.id)
            vector = np.asarray(point.vector, dtype=np.float32)
            if not np.isfinite(vector).all() or np.linalg.norm(vector) == 0:
                raise ValueError('Invalid Indian recipe vector: '+point.id)
            card = {**get_recipe_summary(recipe), 'recipe_id': point.id, 'description': recipe.recipe.description,
                    'cuisine': recipe.recipe.cuisine, 'cookable': True, 'image_url': data.get('image_url')}
            detail = {**card, 'ingredients': row['ingredients'], 'instructions': data['instructions'],
                      'text': None, 'source': row['url'], 'credit': row.get('author') or row['source'],
                      'license': None}
            catalog.recipes[point.id] = recipe
            catalog.vectors[point.id] = vector
            catalog.discovery_vectors[point.id] = vector
            catalog.listings[point.id] = IndexedRecipe(point.id, point.id, settings.INDIA_RECIPE_COLLECTION,
                                                       card, detail, data)
            catalog.verified[point.id] = {'total_minutes': row['minutes'], 'diets': data.get('diets', [])}
        if offset is None:
            break
    return catalog


def hybrid_candidates(hits, query, catalog):
    """Reuse supplied positive-query term scoring after backend eligibility filtering."""
    from cookmate_india.catalog import terms
    query_terms = terms(query)
    def score(hit):
        row = catalog.listings[hit.id].document
        dish = terms(row['title'] + ' ' + row.get('search_hint', ''))
        ingredients = terms(' '.join(row['ingredients']))
        return hit.score + (.22*len(query_terms & (dish|ingredients)) + .25*len(query_terms & dish)) / max(1,len(query_terms))
    return [{'id': hit.id, 'score': score(hit)} for hit in sorted(hits, key=score, reverse=True)]
