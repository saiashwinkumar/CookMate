"""Load the exclusive validated Indian catalog; startup performs no ingestion."""
import logging
import re
import unicodedata
from urllib.parse import urlsplit

import numpy as np

from cookmate_schema import StructuredRecipe
from src.config import settings
from src.ingestion.guided import validate_ready
from src.ingestion.india import read_manifest, VERSION
from src.ingestion.procedure import read_methods
from src.retrieval.listings import IndexedRecipe
from src.tools.summary import get_recipe_summary

logger = logging.getLogger(__name__)


def _dish_alias(text):
    text = ''.join(c for c in unicodedata.normalize('NFKD', text.casefold()) if not unicodedata.combining(c))
    text = re.split(r'\brecipes?\b|[|,(]', text)[0]
    text = re.sub(r'^authentic\s+', '', text)
    return ' '.join(re.findall(r'\w+', text))


def resolve_dish_links(catalog):
    """Resolve source references only to ready recipes using exact catalog aliases."""
    from collections import defaultdict
    aliases = defaultdict(set)
    urls = {}
    for rid, listing in catalog.listings.items():
        if rid not in catalog.recipes:
            continue
        source = listing.detail.get('source') or ''
        urls[source.rstrip('/')] = rid
        for value in (listing.card.get('recipe_name') or '', urlsplit(source).path.strip('/').replace('-', ' ')):
            if alias := _dish_alias(value):
                aliases[alias].add(rid)
    for rid, listing in catalog.listings.items():
        extras = listing.detail.get('extras') or {}
        for field in ('complementary_dishes', 'alternative_dishes'):
            for dish in extras.get(field, []):
                target = urls.get(dish['url'].rstrip('/'))
                if target is None and dish.get('catalog_recipe_id') in catalog.recipes:
                    target = dish['catalog_recipe_id']
                if target is None:
                    for value in (dish['title'], urlsplit(dish['url']).path.strip('/').replace('-', ' ')):
                        matches = aliases.get(_dish_alias(value), set())
                        if len(matches) == 1:
                            target = next(iter(matches))
                            break
                dish['catalog_recipe_id'] = target if target != rid else None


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
            if data.get('recipe_extras'):
                from src.schemas.recipe_extras import RecipeExtras
                try:
                    extras = RecipeExtras.model_validate(data['recipe_extras'])
                    from src.ingestion.extras import recipe_fingerprint
                    if (str(extras.recipe_id), extras.source_revision, str(extras.source_url), extras.recipe_fingerprint) != (point.id, row['revision_id'], row['url'], recipe_fingerprint(recipe)):
                        raise ValueError('Extras source mapping mismatch')
                    detail['extras'] = extras.model_dump(mode='json')
                except ValueError:
                    logger.warning('Ignoring invalid optional extras for recipe %s', point.id)
            methods = read_methods(point.id, recipe, {'instructions_list': data['instructions']})
            detail['instructions'] = [step.action for step in methods[0].instructions]
            detail['procedure'] = methods[0].model_dump(mode='json', exclude={'metadata'})
            catalog.recipes[point.id] = methods[0]
            catalog.cooking_methods[point.id] = methods
            catalog.vectors[point.id] = vector
            catalog.discovery_vectors[point.id] = vector
            catalog.listings[point.id] = IndexedRecipe(point.id, point.id, settings.INDIA_RECIPE_COLLECTION,
                                                       card, detail, data)
            catalog.verified[point.id] = {'total_minutes': row['minutes'], 'diets': data.get('diets', [])}
        if offset is None:
            break
    resolve_dish_links(catalog)
    from src.retrieval.ranking import similar_recipe_ids
    available = {rid: listing.card for rid, listing in catalog.listings.items()
                 if rid in catalog.recipes and listing.card.get('cookable') is True}
    for rid in available:
        catalog.listings[rid].detail['similar_recipes'] = [
            {**available[match['id']], 'similarity':match['score']}
            for match in similar_recipe_ids(rid, available, catalog.vectors)]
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


def search_recipe_extras(client, recipe_id, question, *, k=3, extra_types=None):
    """Opt-in passage retrieval scoped to the active recipe and current extras page."""
    from qdrant_client import models
    from src.schemas.recipe_extras import RecipeExtras
    from src.retrieval.embeddings import embed_query
    from src.retrieval.qdrant import instructed_query
    if not client.collection_exists(settings.INDIA_TIPS_COLLECTION):
        return []
    points = client.retrieve(settings.INDIA_RECIPE_COLLECTION, [recipe_id], with_payload=True)
    if not points or not points[0].payload.get('ready') or not points[0].payload.get('recipe_extras'):
        return []
    extras = RecipeExtras.model_validate(points[0].payload['recipe_extras'])
    if str(extras.recipe_id) != str(recipe_id) or extras.source_revision != points[0].payload.get('revision_id') or str(extras.source_url) != points[0].payload.get('source'):
        raise ValueError('Stale recipe extras source mapping.')
    from src.ingestion.extras import recipe_fingerprint
    if extras.recipe_fingerprint != recipe_fingerprint(StructuredRecipe.model_validate(points[0].payload['structured_recipe'])):
        raise ValueError('Stale recipe extras conversion.')
    conditions = [models.FieldCondition(key=field, match=models.MatchValue(value=value))
            for field, value in {'recipe_id': str(recipe_id), 'revision_id': extras.source_revision,
                                 'page_hash': extras.page_hash, 'embedding_model': settings.EMBEDDING_MODEL}.items()]
    if extra_types is not None:
        if not extra_types:
            return []
        if not set(extra_types) <= {'pro_tips', 'serving_suggestions', 'storage_tips', 'faqs'}:
            raise ValueError('Unknown recipe extra passage type.')
        if not any(getattr(extras, kind) for kind in extra_types):
            return []
        conditions.append(models.FieldCondition(key='extra_type', match=models.MatchAny(any=list(extra_types))))
    return client.query_points(settings.INDIA_TIPS_COLLECTION,
        query=embed_query(instructed_query(settings.INDIA_TIPS_COLLECTION, question)), limit=k,
        query_filter=models.Filter(must=conditions), with_payload=True).points
