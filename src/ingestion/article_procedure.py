"""Resolve source-card actions against numbered full-article instructions."""

from difflib import SequenceMatcher
from hashlib import sha256
import json
import re
import unicodedata
from uuid import NAMESPACE_URL, uuid5

from cookmate_india.import_local import CACHE
from cookmate_schema import StructuredRecipe
from src.ingestion.extras import FAQ, METHOD, SERVING, STORAGE, TIPS, parse_page
from src.ingestion.guided import validate_ready
from src.schemas.recipe_extras import SourceReference


def page_revision(recipe):
    directory = CACHE / 'pages' / str(uuid5(NAMESPACE_URL, recipe.metadata.source))
    try:
        metadata = json.loads((directory / 'latest.json').read_text())
        if metadata['source_url'] == recipe.metadata.source and re.fullmatch('[a-f0-9]{64}', metadata['page_hash']):
            return metadata['page_hash']
    except (OSError, ValueError, KeyError):
        pass
    return None


def cached_page(recipe):
    """Read only the locally saved, fingerprint-checked publisher page."""
    directory = CACHE / 'pages' / str(uuid5(NAMESPACE_URL, recipe.metadata.source))
    try:
        metadata = json.loads((directory / 'latest.json').read_text())
        digest = metadata['page_hash']
        if not re.fullmatch('[a-f0-9]{64}', digest) or metadata['source_url'] != recipe.metadata.source:
            return None
        html = (directory / (digest + '.html')).read_bytes().decode('utf-8')
        if sha256(html.encode()).hexdigest() != digest:
            return None
        return parse_page(html, recipe.metadata.source), digest
    except (OSError, ValueError, KeyError):
        return None


def instruction_groups(page):
    groups, current = [], None
    for block in page.blocks.values():
        heading = block['heading']
        if not METHOD.search(heading) or any(p.search(heading) for p in (SERVING, STORAGE, TIPS, FAQ)):
            current = None
            continue
        numbered = re.match(r'^\d+[.)](?:\s+|$)(.*)', block['text'])
        if numbered:
            current = []
            groups.append(current)
            if numbered[1]:
                current.append(block)
        elif current is not None and block['kind'] == 'paragraph':
            if current and current[-1]['heading'] != heading:
                current = None
            else:
                current.append(block)
    return [group for group in groups if group]


def _comparison(text):
    text = ''.join(c for c in unicodedata.normalize('NFKD', text.casefold()) if not unicodedata.combining(c))
    return re.sub(r'\W+', ' ', text).strip()


def enrich_method(method, page):
    """Use article prose only with a complete, unambiguous source-ordered alignment.

    Numbering is never assumed to match the card: several article groups may
    explain the same action. Unsupported alignments keep their original recipe.
    """
    from src.ingestion.procedure import _conditions, _roles, equipment_in, CORRECTION, COOKING_PROBLEM
    groups = instruction_groups(page)
    if len(groups) < 3:
        return method
    aligned, previous = {}, 0
    for group in groups:
        prose = ' '.join(block['text'] for block in group)
        ranked = sorted(((SequenceMatcher(None, _comparison(prose), _comparison(step.action)).ratio(), i)
                         for i, step in enumerate(method.instructions)), reverse=True)
        score, index = ranked[0]
        if score < .4 or (len(ranked) > 1 and score - ranked[1][0] < .05) or index < previous:
            return method
        previous = index
        aligned.setdefault(index, []).append(group)
    if set(aligned) != set(range(len(method.instructions))):
        return method
    result = method.model_copy(deep=True)
    conditions = [item for item in method.cooking_conditions if item.step_id is None]
    for i, step in enumerate(result.instructions):
        actions, monitoring, corrections, tips, doneness, refs = [], [], [], [], [], []
        for group in aligned[i]:
            correcting = False
            for block in group:
                text = block['text']
                refs.append(SourceReference(url=method.metadata.source + ('#'+block['anchor'] if block['anchor'] else ''),
                                            block_id=block['id'], heading=block['heading'], quote=text))
                if actions and CORRECTION.search(text) and COOKING_PROBLEM.search(text):
                    correcting = True
                if correcting:
                    corrections.append(text)
                    continue
                supplementary = _roles(text) if actions else []
                if supplementary:
                    for role, sentence in supplementary:
                        {'monitoring_checks': monitoring, 'conditional_corrections': corrections,
                         'tips': tips, 'doneness': doneness}[role].append(sentence)
                else:
                    actions.append(text)
        if not actions:
            return method
        step.action = ' '.join(actions)
        step.article_sources = refs
        step.monitoring_checks = list(dict.fromkeys([*step.monitoring_checks, *monitoring]))
        step.conditional_corrections = list(dict.fromkeys([*step.conditional_corrections, *corrections]))
        step.tips = list(dict.fromkeys([*step.tips, *tips]))
        step.equipment = equipment_in(step.action)
        step.duration, condition = _conditions(step.step_id, step.action, doneness)
        if condition:
            conditions.append(condition)
    result.cooking_conditions = conditions
    return validate_ready(StructuredRecipe.model_validate(result.model_dump()))
