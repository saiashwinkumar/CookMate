"""Read the same reviewed recipe FAQ cache across screens and workflows."""

import json
import logging
from functools import lru_cache
from math import isfinite
import re

import httpx
import numpy as np
import ollama

from src.config import settings

logger = logging.getLogger(__name__)
SIMILAR_QUERY_THRESHOLD = .85
FAQ_POLICY_VERSION = 3
AMOUNT = re.compile(r'\d|[¼½¾⅓⅔⅛⅜⅝⅞]')
PRIVATE = {'vector', 'step_scores'}


def cache_path(recipe_id):
    return settings.INDIA_CACHE_PATH / 'generated_faqs' / f'{recipe_id}.json'


@lru_cache(maxsize=256)
def _read(path, mtime):
    return json.loads(path.read_text())


def generated_faqs(catalog, recipe_id, recipe=None):
    from src.ingestion.extras import recipe_fingerprint
    from src.ingestion.step_context import _scaled_source

    methods = catalog.cooking_methods.get(recipe_id, []) if catalog else []
    if not methods:
        return []
    try:
        path = cache_path(recipe_id)
        saved = _read(path, path.stat().st_mtime_ns)
        if saved['signature'][0] != FAQ_POLICY_VERSION or saved.get('embedding_model') != settings.EMBEDDING_MODEL:
            return []
        base = next((method for method in methods if method.method_id == saved['method']), None)
        if base is None or recipe_fingerprint(base) != saved['recipe_fingerprint']:
            return []
        listing = catalog.listings.get(recipe_id)
        extras = listing.detail.get('extras') if listing else None
        if extras and extras['page_hash'] != saved['signature'][5]:
            return []
        if recipe is not None and recipe != base:
            scaled = _scaled_source(base.model_dump_json(), recipe.recipe.servings, None)
            if recipe != scaled:
                return []
            return [entry for entry in saved['entries'] if not AMOUNT.search(entry['answer'])]
        return saved['entries']
    except (OSError, KeyError, ValueError, TypeError):
        return []


def public_faqs(entries):
    return [{key: value for key, value in entry.items() if key not in PRIVATE} for entry in entries]


def normalized(question):
    return ' '.join(question.casefold().strip(' ?.').split())


def generated_reply(entries, message):
    question = normalized(message)
    return next((entry for entry in entries if normalized(entry['question']) == question), None)


def reviewed_source(entry):
    """Use reviewed advice as evidence for a contextual answer, with its original references."""
    return [{**source, 'text': f"Reviewed FAQ: {entry['question']}\n{entry['answer']}"}
            for source in entry['sources']]


def similar_faq(entries, message):
    """Supply a close reviewed answer as evidence, leaving the actual reply contextual."""
    from src.retrieval.embeddings import unit_vectors

    if not entries or not ('?' in message or re.match(r'(?i)\s*(can|could|what|when|where|why|how|is|do|should)\b', message)):
        return None
    try:
        vector = unit_vectors([message], timeout=2.0)[message]
        matches = [(float(vector @ np.asarray(entry['vector'])), entry) for entry in entries
                   if len(entry['vector']) == len(vector)]
        score, entry = max(matches, key=lambda match: match[0], default=(0, None))
        return entry if isfinite(score) and score >= SIMILAR_QUERY_THRESHOLD else None
    except (ValueError, KeyError, ConnectionError, httpx.HTTPError, ollama.ResponseError):
        logger.debug('Reviewed FAQ query embedding unavailable', exc_info=True)
        return None
