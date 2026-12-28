"""Check instruction coverage and retrieve details from matching recipe evidence."""

from collections import Counter, defaultdict
import re

from src.ingestion.article_procedure import article_ref, instruction_groups, local_match, same_method
from src.ingestion.guided import validate_ready
from src.tools.amounts import _parse_amount
from src.tools.ingredients import _mentions, _name_index


_ACTION = re.compile(
    r'\b(?:add|bake|blend|boil|chill|chop|combine|cook|cool|cover|cut|drain|fry|grate|grind|heat|'
    r'knead|marinate|mash|mix|peel|place|pour|reduce|remove|rest|rinse|roast|roll|saut[eé]|'
    r'set aside|shape|simmer|slice|soak|steam|stir|temper|toast|transfer|wash|whisk)\b', re.I)
_TECHNIQUE = re.compile(r'\b(?:gently|evenly|continuously|occasionally|gradually|finely|thinly|roughly|'
                        r'in batches|one at a time|while stirring|stirring (?:well|often)|'
                        r'into (?:cubes|slices|strips|pieces))\b', re.I)
_MEASURE = re.compile(r'[\d¼½¾⅓⅔]\s*(?:cups?|tablespoons?|teaspoons?|tbsps?|tsps?|g(?:rams?)?|kg|ml|lit(?:er|re)s?|pinch(?:es)?)\b'
                      r'|\b(?:to taste|a pinch|a handful)\b', re.I)
_OPTION = re.compile(r'\b(?:instead|alternatively|optional|if you (?:prefer|want)|you can also)\b', re.I)


def more_specific_action(original, evidence, known, same_ingredients):
    if ('how' in known or not _TECHNIQUE.search(evidence)) and ('amount' in known or not _MEASURE.search(evidence)):
        return False
    if original.rstrip('.').casefold() in evidence.casefold():
        return True
    # For a single action, permit intervening quantities or preparation words
    # only if every original content word remains in the source sentence.
    original_actions = _ACTION.findall(original.casefold())
    if len(original_actions) != 1 or original_actions != _ACTION.findall(evidence.casefold()):
        return False
    def content(text):
        return set(re.findall(r'\w+', text.casefold())) - {'the', 'a', 'an', 'then', 'now'}
    return same_ingredients and content(original) <= content(evidence)


def coverage(step, condition, ingredients):
    """Return the supported dimensions. Equipment and timing are optional."""
    from src.ingestion.india import DURATION
    text = step.action
    action = _ACTION.search(text)
    how = _TECHNIQUE.search(text) or len(_ACTION.findall(text)) >= 2 or step.monitoring_checks
    measure = _MEASURE.search(text) or step.quantity_hint_ids or (
        ingredients and re.search(r'\b(?:\d+|one|two|three)\s+(?:large\s+|small\s+)?[a-z]+', text, re.I)
        and not DURATION.search(text))
    return {field for field, supported in (
        ('what', action), ('how', how), ('amount', measure), ('equipment', step.equipment),
        ('heat_time', step.duration or (condition and (condition.temperature or condition.flame_intensity))),
        ('completion', condition and condition.completion_indicator),
    ) if supported}


def review_steps(method, page):
    from src.ingestion.procedure import _conditions, equipment_in

    method = method.model_copy(deep=True)
    steps = method.instructions
    conditions = {condition.step_id: condition for condition in method.cooking_conditions if condition.step_id is not None}
    index = _name_index(method)
    ingredients = {step.step_id: _mentions(index, step.action) for step in steps}
    counts = Counter(pos for matches in ingredients.values() for pos in matches)
    evidence = defaultdict(list)
    if page:
        for group in instruction_groups(page, include_unnumbered=True):
            label = group[0]['heading']
            prose = ' '.join(block['text'] for block in group)
            candidates = [(step, [step.action, *(ref.quote for ref in step.source_instruction_refs)])
                          for step in steps if same_method(label, method, step.action)]
            if sid := local_match(prose, candidates):
                evidence[sid].extend(group)

    for step in steps:
        sid = step.step_id
        condition = conditions.get(sid)
        mentions = ingredients[sid]
        known = coverage(step, condition, mentions)
        ref_ids = {ref.block_id for ref in step.article_sources}
        for block in evidence[sid]:
            text = re.sub(r'^\s*\d+[.)]\s*', '', block['text'])
            if block['id'] in ref_ids or _OPTION.search(text):
                continue
            # Check each sentence as well as its group. A neighboring action
            # can share a photo without being valid evidence for a heat setting.
            if local_match(text, [(candidate, [candidate.action]) for candidate in steps]) != sid:
                continue
            duration, found = _conditions(sid, text, [])
            tools = equipment_in(text)
            adds_detail = False
            if 'equipment' not in known and tools:
                step.equipment = tools
                adds_detail = True
            if not step.duration and duration:
                step.duration = duration
                adds_detail = True
            if found:
                current = condition or found.model_copy(update={
                    'temperature': None, 'flame_intensity': None, 'completion_indicator': None,
                })
                for field in ('temperature', 'flame_intensity', 'completion_indicator'):
                    if not getattr(current, field) and getattr(found, field):
                        setattr(current, field, getattr(found, field))
                        adds_detail = True
                condition = conditions[sid] = current
            if more_specific_action(step.action, text, known, bool(mentions) and _mentions(index, text) == mentions):
                step.action = text
                adds_detail = True
            if adds_detail:
                step.article_sources.append(article_ref(method.metadata.source, block))
                ref_ids.add(block['id'])
                known = coverage(step, condition, mentions)
        if 'amount' not in known and _ACTION.match(step.action) and re.match(r'^(?:add|pour|mix|combine|stir in)\b', step.action, re.I):
            step.quantity_hint_ids = [
                method.ingredients[pos].ingredient_id for pos in sorted(mentions)
                if counts[pos] == 1 and method.ingredients[pos].ingredient_id is not None
                and _parse_amount(method.ingredients[pos].quantity)
                and not re.search(r'\b(?:remaining|half|portion|some|part|divided|reserve)\b', step.action, re.I)
            ]

    pending = []
    merged = []
    for step in steps:
        if len(coverage(step, conditions.get(step.step_id), ingredients[step.step_id])) < 2:
            pending.append(step)
            continue
        if pending:
            step.action = ' '.join(item.action.rstrip('. ') + '.' for item in pending) + ' ' + step.action
            for field in ('source_instruction_refs', 'article_sources', 'monitoring_checks', 'conditional_corrections', 'tips', 'equipment', 'quantity_hint_ids'):
                values = [value for item in [*pending, step] for value in getattr(item, field)]
                setattr(step, field, [value for i, value in enumerate(values) if value not in values[:i]])
            for item in pending:
                conditions.pop(item.step_id, None)
            pending.clear()
        merged.append(step)
    merged.extend(pending)  # No following action to carry trailing source text.
    for i, step in enumerate(merged):
        step.dependencies = [merged[i - 1].step_id] if i else []
    method.instructions = merged
    method.cooking_conditions = [condition for condition in method.cooking_conditions if condition.step_id is None] + list(conditions.values())
    return validate_ready(method)
