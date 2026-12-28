"""Rank publisher FAQs for the displayed cooking step."""

import json
import logging
import re
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from math import sqrt
from pathlib import Path

from src.config import settings
from src.schemas.cooking import CookingSession
from src.schemas.recipe_extras import RecipeExtras
from src.utils.text import _words
from src.tools.editorial import neutral_text

PREP_QUESTION = "What should I have ready before I start this step?"
CHECK_QUESTION = "What should I look or listen for to know this step is going well?"
CACHE_VERSION = 1
ACTIVE_WEIGHT = .8
MIN_FAQ_SIMILARITY = .5
STOP_WORDS = frozenset(
    "a an and are at be can could do does for from have how i in is it me my of on or "
    "should that the their them these this to use was we what when which why will with you your".split()
)
logger = logging.getLogger(__name__)


def _step_text(recipe, step):
    conditions = [item.completion_indicator for item in recipe.cooking_conditions if item.step_id == step.step_id]
    return "\n".join(filter(None, [
        step.title, step.action, *step.equipment, *step.monitoring_checks,
        *step.conditional_corrections, *conditions,
    ]))


def _step_key(text):
    # A serving multiplier alone shouldn't invalidate the semantic match.
    return sha256(re.sub(r"\d+(?:[.,/]\d+)?", "#", text).encode()).hexdigest()


def _faq_text(faq):
    return f"{faq['question']}\n{faq['answer']}"


def _cache_path(recipe_id):
    return settings.INDIA_CACHE_PATH / "faq_context" / f"{recipe_id}.json"


@lru_cache(maxsize=256)
def _read_scores(path: Path, mtime: int):
    return json.loads(path.read_text())


def _signature(extras):
    faq_texts = "\n\n".join(map(_faq_text, extras["faqs"]))
    return [CACHE_VERSION, settings.EMBEDDING_MODEL, extras["page_hash"], sha256(faq_texts.encode()).hexdigest()]


def build_faq_scores(methods, extras: RecipeExtras) -> None:
    """Keep just the cosine scores, so ranking requires no model call during cooking."""
    if not extras.faqs:
        return
    from cookmate_india.import_local import save
    from src.retrieval.embeddings import unit_vectors

    path = _cache_path(extras.recipe_id)
    data = extras.model_dump(mode="json")
    signature = _signature(data)
    texts = {_step_key(text): text for method in methods for step in method.instructions
             if (text := _step_text(method, step))}
    rows = {}
    try:
        saved = _read_scores(path, path.stat().st_mtime_ns)
        if saved["signature"] == signature:
            rows = saved["scores"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    missing = {key: text for key, text in texts.items() if key not in rows}
    if not missing:
        return
    faqs = list(map(_faq_text, data["faqs"]))
    vectors = unit_vectors([*faqs, *missing.values()])
    scores = {key: [round(float(vectors[text] @ vectors[faq]), 6) for faq in faqs]
              for key, text in missing.items()}
    save(path, json.dumps({"signature": signature, "scores": {**rows, **scores}}))


def publisher_faqs(catalog, recipe_id):
    listing = catalog.listings.get(recipe_id) if catalog else None
    return (listing.detail.get("extras") or {}) if listing else {}


def faq_reply(extras, message):
    """An exact FAQ gets the publisher's answer, including its source link."""
    def normalize(question):
        return " ".join(question.casefold().split())

    query = normalize(message)
    for faq in extras.get("faqs", []):
        if normalize(faq["question"]) == query:
            return neutral_text(faq["answer"]), [{
                "title": faq["question"],
                "source": faq["sources"][0]["url"],
                "credit": extras.get("author") or extras.get("publisher"),
            }]
    return None


def _tokens(text):
    return Counter(word for word in _words(text) if word not in STOP_WORDS and not word.isnumeric())


def _lexical_scores(text, faq_vectors):
    """Cosine fallback for a new or revised step while the semantic cache is unavailable."""
    vector = _tokens(text)
    norm = sqrt(sum(n * n for n in vector.values()))
    scores = []
    for faq in faq_vectors:
        faq_norm = sqrt(sum(n * n for n in faq.values()))
        scores.append(
            sum(count * faq[word] for word, count in vector.items()) / (norm * faq_norm)
            if norm and faq_norm else 0.0
        )
    return scores


def step_questions(session: CookingSession, extras: dict, reviewed=()) -> list[str]:
    recipe = session.recipe
    index = next((i for i, step in enumerate(recipe.instructions) if step.step_id == session.current_step), None)
    if index is None:
        return []
    active = recipe.instructions[index]
    history = list(reversed(recipe.instructions[:index]))
    context_steps = [active, *history]
    if history:
        recency = [0.75 ** age for age in range(len(history))]
        total = sum(recency)
        weights = [ACTIVE_WEIGHT, *((1 - ACTIVE_WEIGHT) * weight / total for weight in recency)]
    else:
        weights = [1.0]

    generated = []
    for entry in reviewed:
        if entry['display_phase'] == 'cooking' and active.step_id in entry['relevant_step_ids']:
            score = sum(weight * entry['step_scores'].get(str(step.step_id), 0)
                        for weight, step in zip(weights, context_steps, strict=True))
            if score >= MIN_FAQ_SIMILARITY:
                generated.append((score, entry['question']))
    generated.sort(key=lambda match: match[0], reverse=True)
    suggestions = [question for _, question in generated[:2]]
    if len(suggestions) == 2:
        return suggestions
    fallback = [PREP_QUESTION]
    if active.monitoring_checks or active.conditional_corrections or active.duration or any(
        item.step_id == active.step_id for item in recipe.cooking_conditions
    ):
        fallback.append(CHECK_QUESTION)
    faqs = extras.get("faqs", [])
    if not faqs:
        return suggestions or fallback

    contexts = [_step_text(recipe, step) for step in context_steps]
    scores = None
    try:
        path = _cache_path(session.recipe_id)
        cached = _read_scores(path, path.stat().st_mtime_ns)
        if cached["signature"] == _signature(extras):
            scores = [cached["scores"][_step_key(text)] for text in contexts]
            if any(len(row) != len(faqs) for row in scores):
                scores = None
    except (OSError, ValueError, KeyError, TypeError):
        scores = None
        logger.debug("FAQ score cache unavailable for %s", session.recipe_id)
    if scores is None:
        faq_vectors = [_tokens(_faq_text(faq)) for faq in faqs]
        scores = [_lexical_scores(text, faq_vectors) for text in contexts]

    similarities = [sum(w * row[i] for w, row in zip(weights, scores)) for i in range(len(faqs))]
    ranked = sorted((i for i, score in enumerate(similarities) if score >= MIN_FAQ_SIMILARITY),
                    key=similarities.__getitem__, reverse=True)
    return [*suggestions, *(faqs[i]['question'] for i in ranked)][:2] or fallback
