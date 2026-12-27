"""Incremental, source-faithful ingestion of the supplied Indian recipe manifest."""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import ollama
from uuid import NAMESPACE_URL, uuid5

from cookmate_schema import RecipeDetails, RecipeIngredient, RecipeInstruction, RecipeCookingCondition, RecipeEquipment, RecipeMetadata, StructuredRecipe
from cookmate_india.catalog import read_data
from cookmate_india.import_local import as_document, CACHE, save
from src.config import settings
from src.ingestion.guided import validate_ready
from src.retrieval.qdrant import open_client, index_docs
from src.tools.amounts import _parse_amount
from src.utils.text import _numeric_text

VERSION = 'india-source-3'
NUMBER = r'(?:\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)'
AMOUNT = re.compile(rf'^({NUMBER}(?:\s*(?:to|[-–—])\s*{NUMBER})?)\s*(.*)$', re.I)
UNIT = re.compile(r'^(tablespoons?|teaspoons?|tbsp|tsp|cups?|grams?|kilograms?|kg|g|millilit(?:er|re)s?|ml|lit(?:er|re)s?|l|inches|inch|pinches|pinch|cloves?)\b\.?\s*', re.I)
DURATION = re.compile(r'\b\d+(?:\s*(?:to|[-–])\s*\d+)?\s*(?:minutes?|mins?|hours?|hrs?|seconds?|secs?)\b', re.I)
HEADING = re.compile(r'^(?:(?:pressure )?cooking\b|sautéing\b|sauteing\b|roasting\b|frying\b|grinding\b|mixing\b|blending\b|boiling\b|soaking\b|kneading\b|preparing\b|steaming\b|baking\b|serving\b|rolling\b|making\b|preparation\b|how to\b|to (?:make|prepare|cook|saute|sauté|fry|serve|store)\b|serving suggestions?\b|storage\b|storing\b|tips\b|notes\b)', re.I)
METHOD = re.compile(r'\b(instant pot|pressure cooker|stove ?top|air ?fry(?:er|ing)?|deep ?fry(?:ing)?|oven|pan ?fry(?:ing)?)\b', re.I)


def read_manifest():
    rows, _ = read_data()
    if Counter(row['source'] for row in rows) != {'Swasthi': 100, 'Dassana': 100}:
        raise ValueError('The manifest must contain 100 recipes from each publisher.')
    for row in rows:
        if row['id'] != str(uuid5(NAMESPACE_URL, row['url'])) or row['key'] != row['url']:
            raise ValueError('Broken canonical URL / recipe ID mapping: ' + row['id'])
    return rows


def ingredient(line, position):
    """Parse only explicit leading measurements; preserve all original lines in remarks."""
    text = _numeric_text(line)
    match = AMOUNT.match(text)
    quantity, unit, name = None, None, line
    if match:
        amount, remainder = match.groups()
        if remainder and not remainder.lstrip().startswith(('+', '/', 'or ', '−', '‑', '‐')):
            amount = re.sub(r'\s+to\s+', '–', amount)
            _parse_amount(amount)
            quantity, name = amount, remainder.strip()
            found = UNIT.match(name)
            if found:
                rest = name[found.end():].strip()
                if found.group(1).lower() not in {'clove', 'cloves'} or (rest and not rest.startswith('(')):
                    unit, name = found.group(1), rest
            # Secondary measurements and preparation notes stay source text.
            name = re.sub(r'^\([^)]*\)\s*', '', name).strip()
    if not name:
        name, quantity, unit = line, None, None
    optional = True if re.search(r'\boptional\b', line, re.I) else None
    return RecipeIngredient(ingredient_id=position, name=name, quantity=quantity, unit=unit,
                            preparation_state=None, optionality=optional)


def procedure(raw):
    """Keep verbatim actions of the first method; preserve other sections as notes."""
    actions, notes = [], []
    primary_method = None
    omit_section = False
    for entry in raw['instructions_list']:
        text = ' '.join(entry.split())
        if not text:
            continue
        short_heading = len(text.split()) <= 14 and not re.search(r'[.!?;,]', text)
        method_label = METHOD.match(text) and not re.search(r'\b(add|pour|mix|take|heat|cook|put|place|remove|stir)\b', text, re.I)
        make_title = text.lower().startswith('make ') and text[5:].lower() in raw['title'].lower()
        heading = short_heading and (HEADING.search(text) or method_label or make_title or
                    text.casefold().startswith(('for ', 'assembling ', 'garnishing ')))
        if heading:
            method = METHOD.search(text)
            numbered = re.search(r'\bmethod\s*(\d+)\b', text, re.I)
            if method or numbered:
                label = ('method-'+numbered.group(1)) if numbered else re.sub(r'\s+', '', method.group(1).lower())
                if primary_method is None:
                    primary_method = label
                omit_section = label != primary_method
            elif re.match(r'^(?:serving|garnishing|assembling|making|to make)', text, re.I):
                omit_section = False
            if re.match(r'^(?:storage|storing|tips|notes)', text, re.I):
                omit_section = True
            notes.append(text)
            continue
        if omit_section or re.match(r'^(?:you can (?:also )?(?:serve|make|store)|another idea|alternatively)', text, re.I):
            notes.append(text)
            continue
        actions.append(text)
    if not actions:
        raise ValueError('No complete source instructions remain after removing headings.')
    return actions, notes


def source_equipment(actions):
    from src.tools.scheduling import _TOOLS
    text = ' '.join(actions).lower()
    names = set(_TOOLS.findall(text))
    names.update(re.findall(r'\b(?:pressure cooker|instant pot|mortar|pestle|grinder)\b', text))
    return [RecipeEquipment(name=name, necessity='unspecified') for name in sorted(names)]


def normalize(row, raw):
    actions, notes = procedure(raw)
    conditions, steps = [], []
    for position, action in enumerate(actions, 1):
        times = list(dict.fromkeys(DURATION.findall(action)))
        steps.append(RecipeInstruction(step_id=position, action=action,
            duration=times[0] if len(times) == 1 else None,
            dependencies=[position - 1] if position > 1 else [], ingredient_ids=None))
        heat = re.search(r'\b(low|medium(?:[- ]high|[- ]low)?|high)(?:\s+to\s+(?:medium|high|low))?\s+(?:heat|flame)\b', action, re.I)
        temp = re.search(r'\b\d+(?:\s*(?:to|[-–])\s*\d+)?\s*(?:°\s*[CF]|degrees?\s*(?:Celsius|Fahrenheit))\b', action, re.I)
        cue = re.search(r'\buntil\s+([^.;]+)', action, re.I)
        if heat or temp or cue:
            conditions.append(RecipeCookingCondition(step_id=position,
                temperature=temp.group(0) if temp else None, flame_intensity=heat.group(0) if heat else None,
                completion_indicator=cue.group(0) if cue else None))
    recipe = StructuredRecipe(
        recipe=RecipeDetails(name=row['title'], cuisine=row.get('cuisine'), description=raw.get('description'),
            servings=row.get('yield_text'), difficulty=None,
            cooking_time=f"{row['minutes']} minutes" if row.get('minutes') else None,
            remarks=['Source ingredients: ' + line for line in row['ingredients']] + notes +
                    ['Source actions are kept verbatim in source order; alternate method sections are preserved as notes.']),
        ingredients=[ingredient(line, i) for i, line in enumerate(row['ingredients'], 1)],
        equipment=source_equipment(actions), instructions=steps, cooking_conditions=conditions,
        metadata=RecipeMetadata(source=row['url'], revision_id=row['revision_id'], extraction_version=VERSION))
    return validate_ready(recipe)


def structured_path(row):
    return settings.INDIA_CACHE_PATH / 'structured' / (row['id'] + '.json')


def prepare(row):
    path = structured_path(row)
    if path.exists():
        try:
            cached = json.loads(path.read_text())
            if cached.get('version') == VERSION and cached.get('revision_id') == row['revision_id']:
                result = validate_ready(StructuredRecipe.model_validate(cached['recipe']))
                if result.metadata.source == row['url'] and result.metadata.revision_id == row['revision_id']:
                    as_document(row, with_steps=True)
                    raw = json.loads((CACHE / 'cards' / (row['id'] + '.json')).read_text())
                    return result, raw
        except (ValueError, KeyError, TypeError):
            pass  # A corrupt derived cache is rebuilt from the verified source card.
    # The supplied scraper checks robots, canonical IDs and the source revision.
    as_document(row, with_steps=True)
    raw = json.loads((CACHE / 'cards' / (row['id'] + '.json')).read_text())
    result = normalize(row, raw)
    save(path, json.dumps({'version': VERSION, 'revision_id': row['revision_id'],
                          'recipe': result.model_dump(mode='json')}, ensure_ascii=False))
    return result, raw


def document(row, recipe, raw):
    labels = raw.get('dietary_restrictions') or []
    labels = [labels] if isinstance(labels, str) else labels
    source_diets = []
    for label in labels:
        value = str(label).lower().replace(' ', '').split('/')[-1]
        if value == 'vegetariandiet': source_diets.append('Vegetarian')
        if value == 'vegandiet': source_diets.extend(['Vegan', 'Vegetarian'])
    image = raw.get('image')
    image = image if isinstance(image, str) and image.startswith(('https://', 'http://')) else None
    return {**row, 'diets': sorted(set(source_diets)), 'key': row['url'], 'recipe_id': row['id'], 'pageid': row['id'],
        'recipe_name': row['title'], 'publisher': row['source'], 'source': row['url'],
        'credit': row.get('author') or row['source'], 'kind': 'recipe', 'catalog_id': 'india_200',
        'ready': True, 'conversion_version': VERSION, 'structured_recipe': recipe.model_dump(mode='json'),
        'instructions': raw['instructions_list'], 'description': raw.get('description'),
        'image_url': image,
        'text': '\n'.join([row['search_hint'], row['text'], 'Reported yield: '+str(row.get('yield_text')),
                           'Ingredients:', *row['ingredients'], 'Instructions:', *[s.action for s in recipe.instructions]])}


def ingest(limit=None, *, extras=False, extras_llm=True, refresh_extras=False, index_extra_tips=False,
           procedure_llm=False):
    rows = read_manifest()
    ordered = [r for pair in zip(rows[:100], rows[100:]) for r in pair]
    selected = ordered[:limit] if limit else ordered
    report_path = settings.INDIA_CACHE_PATH / 'report.json'
    previous = json.loads(report_path.read_text()) if report_path.exists() else {}
    results = previous.get('recipes', {})
    with closing(open_client()) as client:
        for number, row in enumerate(selected, 1):
            status = {'source': row['source'], 'url': row['url'], 'extracted': False,
                      'validated': False, 'indexed': False}
            try:
                recipe, raw = prepare(row)
                from src.ingestion.procedure import build_cached_procedure
                methods, assisted = build_cached_procedure(row, recipe, raw, use_llm=procedure_llm,
                                                           build_context=False)
                status['procedure'] = {'methods': len(methods), 'llm_assisted': assisted}
                status.update(extracted=True, validated=True)
                index_docs(client, settings.INDIA_RECIPE_COLLECTION, [document(row, recipe, raw)],
                           preserve_fields=('recipe_extras',))
                status['indexed'] = True
                print(f"{number}/{len(selected)} READY {row['source']} {row['title']}", flush=True)
            except Exception as exc:
                if client.collection_exists(settings.INDIA_RECIPE_COLLECTION):
                    client.set_payload(settings.INDIA_RECIPE_COLLECTION, {'ready': False}, points=[row['id']])
                status['error'] = f'{type(exc).__name__}: {str(exc)[:500]}'
                print(f"{number}/{len(selected)} FAILED {row['id']} {status['error']}", flush=True)
            if status['indexed'] and extras:
                from src.ingestion.extras import prepare_extras, attach_extras, index_tips
                from src.schemas.recipe_extras import EXTRA_FIELDS
                try:
                    result = prepare_extras(row, recipe, use_llm=extras_llm, refresh=refresh_extras)
                    attach_extras(client, row, result)
                    status['extras'] = {'status': result.llm_status, 'page_hash': result.page_hash,
                        'counts': {field: len(getattr(result, field)) for field in EXTRA_FIELDS},
                        'warnings': result.warnings}
                    if index_extra_tips:
                        status['extras']['tips_indexed'] = index_tips(client, result)
                    from src.ingestion.procedure import read_methods
                    from src.ingestion.step_context import build_associations
                    try:
                        build_associations(row, read_methods(row['id'], recipe, raw), result)
                        status['extras']['step_context'] = 'ready'
                    except (ConnectionError, OSError, ValueError, ollama.ResponseError) as exc:
                        status['extras']['step_context'] = f'unavailable ({type(exc).__name__})'
                    print(f"{number}/{len(selected)} EXTRAS {result.llm_status} {row['title']}", flush=True)
                except Exception as exc:
                    # Optional page extras must never make a valid cooking recipe unavailable.
                    status['extras'] = {'status': 'failed', 'error': f'{type(exc).__name__}: {str(exc)[:300]}'}
                    print(f"{number}/{len(selected)} EXTRAS FAILED {row['id']} {status['extras']['error']}", flush=True)
            elif status['indexed'] and 'extras' in results.get(row['id'], {}):
                status['extras'] = results[row['id']]['extras']
            results[row['id']] = status
            output = {'manifest_count': len(rows), 'source_counts': dict(Counter(r['source'] for r in rows)),
                      'recipes': results, 'embedding_model': settings.EMBEDDING_MODEL,
                      'supplied_embeddings': 'not reused: quantized ONNX encoder differs from Ollama'}
            save(report_path, json.dumps(output, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--extras', action='store_true', help='Extract publisher article extras with the local ingestion LLM')
    parser.add_argument('--extras-parser-only', action='store_true', help='Extract HTML-backed extras without a model call')
    parser.add_argument('--refresh-extras', action='store_true', help='Fetch fresh page HTML and recheck the source card')
    parser.add_argument('--index-extra-tips', action='store_true', help='Also index individual tips/FAQs in a dedicated collection')
    parser.add_argument('--procedure-llm', action='store_true', help='Normalize source procedure roles with the local ingestion model')
    args = parser.parse_args()
    if args.audit:
        rows = read_manifest()
        print(json.dumps({'count': len(rows), 'sources': dict(Counter(r['source'] for r in rows)),
                          'embeddings': 'ONNX archive is not reused by the Ollama application'}, indent=2))
        return
    if args.limit is not None and not 1 <= args.limit <= 200:
        parser.error('--limit must be between 1 and 200')
    report = ingest(args.limit, extras=args.extras or args.extras_parser_only or args.refresh_extras or args.index_extra_tips,
                    extras_llm=not args.extras_parser_only, refresh_extras=args.refresh_extras,
                    index_extra_tips=args.index_extra_tips, procedure_llm=args.procedure_llm)
    print('Ready:', sum(s['indexed'] for s in report['recipes'].values()), 'of 200', flush=True)
    if args.extras or args.extras_parser_only or args.refresh_extras or args.index_extra_tips:
        print('Extras:', dict(Counter(s['extras']['status'] for s in report['recipes'].values() if 'extras' in s)), flush=True)


if __name__ == '__main__':
    main()
