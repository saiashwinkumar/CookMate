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


def instruction_groups(page, *, include_unnumbered=False):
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
        elif block['kind'] == 'paragraph':
            if current is not None and (not current or current[-1]['heading'] == heading):
                current.append(block)
            elif include_unnumbered:
                groups.append([block])
                current = None
            else:
                current = None
    return [group for group in groups if group]


def _comparison(text):
    text = ''.join(c for c in unicodedata.normalize('NFKD', text.casefold()) if not unicodedata.combining(c))
    return re.sub(r'\W+', ' ', text).strip()


_CONTEXT_WORDS = set('a an the it them this these or and to of for in on with then now add use well make cook recipe step until if as is be you your will should'.split())
_APPLIANCES = re.compile(r'\b(?:instant pot|air[ -]fryer|pressure cooker|microwave|oven)\b', re.I)
_BRANCH = re.compile(r'\b(?:recipe|method|option)\s*([2-9])\b', re.I)


def same_method(label, method, text=''):
    """Check explicit source section labels before matching nearby instructions."""
    name = method.method_name or ''
    if any(number not in _BRANCH.findall(name) for number in _BRANCH.findall(label)):
        return False
    appliances = {key.replace('-', ' ') for key in _APPLIANCES.findall(label.casefold())}
    expected = name.casefold().replace('-', ' ')
    if method.method_id != 'primary' and not (
            appliances & set(_APPLIANCES.findall(expected))
            or (name and name.casefold() in label.casefold())):
        return False
    return not appliances or any(tool in expected or tool in text.casefold().replace('-', ' ') for tool in appliances)


def local_match(text, candidates):
    """Match one nearby passage to one step. Generic or tied matches abstain."""
    text = _comparison(re.sub(r'^\s*\d+[.)]\s*', '', text))
    words = set(text.split()) - _CONTEXT_WORDS
    if len(words) < 2:
        return None
    scores = []
    for step, passages in candidates:
        best = 0.
        for passage in passages:
            action = _comparison(passage)
            tokens = set(action.split()) - _CONTEXT_WORDS
            overlap = words & tokens
            if len(overlap) < 2:
                continue
            if text == action or (len(words) >= 3 and f' {text} ' in f' {action} '):
                best = 1.
                break
            coverage = len(overlap) / min(len(words), len(tokens))
            precision = len(overlap) / max(len(words), len(tokens))
            score = .60 * coverage + .25 * precision + .15 * SequenceMatcher(None, text, action).ratio()
            best = max(best, score)
        scores.append((best, step.step_id))
    scores.sort(reverse=True)
    if scores and scores[0][0] >= .68 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= .09):
        return scores[0][1]
    return None


def article_ref(source, block):
    return SourceReference(url=source + ('#' + block['anchor'] if block['anchor'] else ''),
                           block_id=block['id'], heading=block['heading'] or None, quote=block['text'])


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
                refs.append(article_ref(method.metadata.source, block))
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
