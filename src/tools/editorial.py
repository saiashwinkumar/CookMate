"""Neutral display wording with intact publisher evidence and executable recipes."""

import json
import re
from functools import lru_cache
from hashlib import sha256

from src.config import settings

PERSONAL = re.compile(r"\b(?:I(?!\.e\b)|I've|I'm|I'd|I'll|my|mine|we|we've|we're|our|ours|personally)\b", re.I)
NUMBERS = re.compile(r'\d+(?:[./]\d+)?|[¼½¾⅓⅔⅛⅜⅝⅞]')
VERSION = 1
TEXT_FIELDS = frozenset({
    'action', 'text', 'answer', 'message', 'content', 'remarks', 'monitoring_checks', 'conditional_corrections',
    'tips', 'source_tips', 'completion_indicator', 'instructions', 'details', 'recovery',
})
EVIDENCE_FIELDS = frozenset({'sources', 'source_instruction_refs', 'article_sources', 'metadata', 'modifications'})


def cache_path():
    return settings.INDIA_CACHE_PATH / 'editorial.json'


@lru_cache(maxsize=4)
def _read(path, mtime):
    return json.loads(path.read_text())


def text_key(text):
    return sha256(text.encode()).hexdigest()


def text_template(text):
    return NUMBERS.sub('⟪amount⟫', text)


def neutral_text(text):
    if not PERSONAL.search(text):
        return text
    path = cache_path()
    try:
        cached = _read(path, path.stat().st_mtime_ns)
        if cached['version'] == VERSION:
            exact = cached['texts'].get(text_key(text))
            if exact is not None:
                return exact
            template = cached.get('templates', {}).get(text_key(text_template(text)))
            amounts = NUMBERS.findall(text)
            if template and template.count('⟪amount⟫') == len(amounts):
                values = iter(amounts)
                return re.sub('⟪amount⟫', lambda _: next(values), template)
    except (OSError, ValueError, KeyError):
        pass
    return text


def display_content(value, field=None):
    """Apply cached wording only to prose. Source quotes, IDs and links stay exact."""
    if field in EVIDENCE_FIELDS:
        return value
    if isinstance(value, dict):
        if value.get('role') == 'user':
            return value
        if field in {'serving_guidance', 'storage_guidance'}:
            return {**value, 'quote': neutral_text(value['quote'])}
        return {name: display_content(item, name) for name, item in value.items()}
    if isinstance(value, list):
        edited = [display_content(item, field) for item in value]
        return [item for item in edited if item != '' and not (
            isinstance(item, dict) and 'text' in item and not item['text']
        )]
    if isinstance(value, str) and field in TEXT_FIELDS:
        return neutral_text(value)
    return value
