"""Match publisher photos and advice offline, then check them against the live draft."""

import json
import logging
import re
from functools import lru_cache

import ollama

from cookmate_india.import_local import save
from src.config import settings
from src.ingestion.article_procedure import cached_page, instruction_groups, local_match, same_method
from src.ingestion.extras import key, recipe_fingerprint
from src.ingestion.procedure import equipment_in
from src.retrieval import embeddings
from src.tools.ingredients import _mentions, _name_index
from src.tools.step_questions import build_faq_scores
from src.utils.text import _words

VERSION = 8
MIN_TIP_SCORE = .58
MIN_IMAGE_SCORE = .76
TECHNIQUES = {
    'chop': r'chop|dice|mince|slice|peel|grate|rinse|wash', 'soak': r'soak|rehydrat', 'mix': r'mix|stir|fold',
    'blend': r'blend|grind|puree|consistency|thin out|thicken', 'fry': r'fry|saut|sear|brown|sizzle', 'boil': r'boil|simmer',
    'steam': r'steam', 'pressure': r'pressure cook|instant pot', 'roast': r'roast|toast|bake',
    'dough': r'knead|roll|shape', 'season': r'season|garnish|temper', 'drain': r'drain|strain',
    'cook': r'cook|tender|soften|wilt', 'add': r'add|pour|stir in', 'heat': r'heat|warm',
    'finish': r'fluff|fluffy',
}
ALTERNATE_PHOTO = re.compile(r'\b(?:instant pot|air[ -]?fry(?:er)?|pressure cooker|(?:method|recipe)\s*[2-9])\b', re.I)
QUALITY_ADVICE = re.compile(r'\b(?:fresh|firm|juicy|shrunken|limp|dried|softened)\b', re.I)
INGREDIENT_MEASURE = re.compile(r'(?:\d|[¼½¾⅓⅔⅛⅜⅝⅞])\s*(?:cups?|tablespoons?|teaspoons?|tbsp|tsp|grams?|kilograms?|kg|g|ml|litres?|liters?)\b', re.I)
CONTEXT_STOP_WORDS = set('fresh firm tender dried grated peeled ground chopped sliced minced roasted raw aged large small medium green red black white optional for to and or as needed required taste cup cups gram grams teaspoon teaspoons tablespoon tablespoons tbsp tsp pinch cook cooking pressure grinding'.split())


def _context_index(recipe):
    """Recipe-scoped wording variants used by publisher tips, without changing ingredients."""
    index = {phrase: positions for phrase, positions in _name_index(recipe).items()
             if not all(word in CONTEXT_STOP_WORDS or word.isnumeric() for word in phrase)}
    for variants in [('beetroot', 'beet', 'beets'), ('green chili', 'green chilli', 'green chilies', 'green chillies')]:
        positions = set().union(*(_mentions(index, variant) for variant in variants))
        if len(positions) == 1:
            for alias in variants:
                index.setdefault(_words(alias), positions)
    return index


def _tip_context(recipe, step):
    title = recipe.recipe.name or ''
    if any(re.search(r'\b' + name + r'\b', step.action, re.I) and re.search(r'\b' + name + r'\b', title, re.I)
           for name in ('chutney', 'curry', 'sauce', 'dough', 'batter', 'rice')):
        return step.action + '\nDish: ' + title
    return step.action


def path_for(recipe_id):
    return settings.INDIA_CACHE_PATH / 'step_context' / f'{recipe_id}.json'


@lru_cache(maxsize=256)
def _read(path, modified):
    return json.loads(path.read_text())


def _techniques(text):
    normalized = key(text)
    return {name for name, pattern in TECHNIQUES.items() if re.search(r'\b(?:' + pattern + r')\w*', normalized)}


def _applies(index, context, evidence):
    ingredients = _mentions(index, evidence)
    if not ingredients or not ingredients <= _mentions(index, context):
        return False
    ingredient_selection = (QUALITY_ADVICE.search(evidence)
                            and _techniques(context) & {'chop', 'add'}
                            and not re.search(r'\b(?:store|storage|leftovers?|refrigerat\w*|freez\w*)\b', evidence, re.I))
    label = evidence.split(':', 1)[0] if ':' in evidence[:80] else ''
    evidence_actions = _techniques(label) or _techniques(evidence)
    if not ingredient_selection and not evidence_actions & _techniques(context):
        return False
    tools = set(equipment_in(evidence))
    return tools <= set(equipment_in(context))


def _usable_image(image, original):
    # An appliance-specific or alternate method photo needs explicit evidence in the step.
    scope = ' '.join([image.caption or '', image.alt_text or '', *(ref.heading or '' for ref in image.sources)])
    if all(ref.quote.strip().casefold() == 'related recipes' for ref in image.sources):
        return False
    return all(match[0].lower() in original.lower() for match in ALTERNATE_PHOTO.finditer(scope))


def build_associations(row, methods, extras):
    """Vectorize individual tips and original source paragraphs before resolving step IDs."""
    try:
        build_faq_scores(methods, extras)
    except (OSError, ValueError, ConnectionError, ollama.ResponseError):
        logging.getLogger(__name__).warning('FAQ embeddings unavailable for %s', row['id'])
    path = path_for(row['id'])
    source = extras.model_dump_json()
    from hashlib import sha256
    signature = [VERSION, settings.EMBEDDING_MODEL, sha256(source.encode()).hexdigest(),
                 [recipe_fingerprint(method) for method in methods]]
    previous = {}
    try:
        previous = _read(path, path.stat().st_mtime_ns)
        if previous['signature'] == signature:
            return
    except (OSError, ValueError, KeyError):
        pass
    tip_texts = [tip.text for tip in extras.pro_tips]
    photo_texts = [' '.join(filter(None, [*image.surrounding_text, image.caption, image.alt_text]))
                   for image in extras.step_images]
    texts = tip_texts + [s.action for method in methods for s in method.instructions]
    texts += [_tip_context(method, step) for method in methods for step in method.instructions]
    texts += [ref.quote for method in methods for step in method.instructions for ref in step.source_instruction_refs]
    texts += [text for text in photo_texts if text]
    vectors = embeddings.unit_vectors(texts)
    nearby_groups = {}
    if (article := cached_page(methods[0])) and article[1] == extras.page_hash:
        for group in instruction_groups(article[0], include_unnumbered=True):
            for block in group:
                nearby_groups[block['id']] = ' '.join(part['text'] for part in group)
    associations = {}
    for method in methods:
        index = _context_index(method)
        by_step = {}
        for step in method.instructions:
            candidates = []
            context = _tip_context(method, step)
            for tip in extras.pro_tips:
                score = float(vectors[context] @ vectors[tip.text])
                incomplete_reference = re.match(r'^(?:this|that)\s+(?:makes|gives|helps|will)\b', tip.text, re.I)
                if (score >= MIN_TIP_SCORE and not incomplete_reference and _applies(index, context, tip.text)
                        and key(context) != key(tip.text)):
                    candidates.append((score, tip))
            selected = sorted(candidates, key=lambda item: item[0], reverse=True)[:2]
            by_step[str(step.step_id)] = {
                'tips': [{'text': tip.text, 'source': str(tip.sources[0].url), 'similarity': round(score, 4)}
                         for score, tip in selected], 'images': [],
            }
        if method.method_id:
            for image, photo_text in zip(extras.step_images, photo_texts, strict=True):
                if not photo_text or image.purpose == 'finished':
                    continue
                candidates = []
                source_ids = {ref.block_id for ref in image.sources}
                heading = image.sources[0].heading or ''
                eligible = [step for step in method.instructions
                            if same_method(heading, method, step.action)
                            and _usable_image(image, step.action + ' ' + (method.method_name or ''))]
                direct_ids = {step.step_id for step in eligible
                              if source_ids & {ref.block_id for ref in step.article_sources}}
                if not direct_ids:
                    passages = [(step, [step.action, *(ref.quote for ref in step.source_instruction_refs)])
                                for step in eligible]
                    # The DOM's adjacent instruction text has priority over
                    # alt text and embeddings. Conflicting local matches abstain.
                    if match := local_match(' '.join(image.surrounding_text), passages):
                        direct_ids.add(match)
                    if not direct_ids:
                        direct_ids = {match for nearby in image.surrounding_text
                                      if (match := local_match(nearby, passages))}
                    if not direct_ids:
                        context = {nearby_groups[bid] for bid in source_ids if bid in nearby_groups}
                        direct_ids = {match for nearby in context if (match := local_match(nearby, passages))}
                for step in eligible:
                    if direct_ids and step.step_id not in direct_ids:
                        continue  # Explicit article evidence takes precedence over similarity.
                    originals = [ref.quote for ref in step.source_instruction_refs]
                    if not originals:
                        continue
                    score = 1.0 if step.step_id in direct_ids else 0.0
                    nearby = [key(re.sub(r'^\d+[.)]?\s*', '', text)) for text in image.surrounding_text]
                    for source_text in originals:
                        if any(len(text) >= 35 and (text in key(source_text) or key(source_text) in text) for text in nearby):
                            score = 1.0
                            break
                        if _applies(index, source_text, photo_text):
                            score = max(score, float(vectors[source_text] @ vectors[photo_text]))
                    if score >= MIN_IMAGE_SCORE:
                        candidates.append((score, step.step_id))
                candidates.sort(reverse=True)
                if candidates and (len(candidates) == 1 or candidates[0][0] - candidates[1][0] >= .08):
                    score, sid = candidates[0]
                    by_step[str(sid)]['images'].append({
                        'url': str(image.image_url), 'caption': image.caption, 'alt': image.alt_text,
                        'source': str(image.sources[0].url), 'similarity': round(score, 4),
                    })
        associations[recipe_fingerprint(method)] = by_step
    legacy = {}
    if previous.get('page_hash') == extras.page_hash and previous.get('signature', [None, None])[1] == settings.EMBEDDING_MODEL:
        legacy = previous.get('associations', {}) if previous['signature'][0] < VERSION else previous.get('previous_associations', {})
    save(path, json.dumps({'signature': signature, 'page_hash': extras.page_hash, 'associations': associations,
                           'previous_associations': legacy}, ensure_ascii=False))


@lru_cache(maxsize=128)
def _scaled_source(snapshot, servings, baseline_servings):
    from cookmate_schema import StructuredRecipe
    from src.tools.edits import scale_servings
    source = StructuredRecipe.model_validate_json(snapshot)
    if servings == source.recipe.servings:
        return source
    if baseline_servings is not None:
        from src.tools.amounts import _servings
        try:
            _servings(source.recipe.servings)
        except ValueError:
            source.recipe.servings = str(baseline_servings)
    return scale_servings(source, servings)


def _step_tools(step):
    text = ' '.join([step.action, *step.monitoring_checks, *step.conditional_corrections])
    return {key(name) for name in [*equipment_in(text), *step.equipment]}


def _equipment_allows(step, available, unavailable):
    tools = _step_tools(step)
    blocked = {key(name) for name in unavailable}
    if tools & blocked:
        return False
    # A supplied list should not hide a pan photo just because it omits common
    # utensils. Explicitly missing specialized appliances still invalidate it.
    appliances = tools & {'instant pot', 'pressure cooker', 'air fryer', 'oven', 'blender', 'grinder', 'processor'}
    return available is None or appliances <= {key(name) for name in available}


def same_step_context(before, after, step):
    """Check whether original step assistance still applies after another part of the recipe changes."""
    original = next((item for item in before.instructions if item.step_id == step.step_id), None)
    if original != step or before.method_id != after.method_id:
        return False
    from src.tools.ingredients import _mentions, _name_index

    used = set(step.ingredient_ids or []) | set(step.quantity_hint_ids)
    tools = _step_tools(step)
    text = ' '.join([step.action, *step.monitoring_checks, *step.conditional_corrections])

    def context(recipe):
        mentioned = _mentions(_name_index(recipe), text)
        unknown = step.ingredient_ids is None and not (used or mentioned)
        return (
            [item for index, item in enumerate(recipe.ingredients)
             if unknown or index in mentioned or item.ingredient_id in used],
            [item for item in recipe.equipment if key(item.name) in tools],
            [item for item in recipe.cooking_conditions if item.step_id in (None, step.step_id)],
        )

    return context(before) == context(after)


def step_assistance(recipe_id, recipe, step, *, method, verified_page_hash=None,
                    baseline_servings=None, available_equipment=None, unavailable_equipment=()):
    """Revalidate against the actual snapshot, including changed ingredients and tools."""
    if method is None or recipe.metadata.source != method.metadata.source or recipe.metadata.revision_id != method.metadata.revision_id:
        return {}
    try:
        expected = _scaled_source(method.model_dump_json(), recipe.recipe.servings, baseline_servings)
    except (ValueError, TypeError):
        return {}
    if not same_step_context(expected, recipe, step) or not _equipment_allows(
        step, available_equipment, unavailable_equipment
    ):
        return {}
    result = {'source_tips': step.tips[:2]} if step.tips else {}
    if not verified_page_hash:
        return result
    path = path_for(recipe_id)
    try:
        stored = _read(path, path.stat().st_mtime_ns)
        if stored['signature'][:2] == [VERSION, settings.EMBEDDING_MODEL] and stored.get('page_hash') == verified_page_hash:
            fingerprint = recipe_fingerprint(method)
            matches = stored['associations'].get(fingerprint) or stored.get('previous_associations', {}).get(fingerprint, {})
            found = matches[str(step.step_id)]
            changed_portions = recipe.recipe.servings != method.recipe.servings
            tips = [tip for tip in found['tips'] if not changed_portions or not INGREDIENT_MEASURE.search(tip['text'])]
            result.update(tips=tips[:2], images=found['images'], portion_adjusted=changed_portions)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return result
