"""Build and audit grounded recipe FAQs offline using the local ingestion model."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import logging
import re

from qdrant_client import QdrantClient, models

from cookmate_india.import_local import save
from src.config import settings
from src.ingestion.article_procedure import cached_page
from src.ingestion.extras import recipe_fingerprint
from src.llm.client import structured
from src.retrieval.catalog import load_catalog
from src.retrieval.embeddings import unit_vectors
from src.retrieval.qdrant import instructed_query, open_client, search
from src.schemas.recipe_faq import Candidate, Candidates, DraftAnswer, DraftAnswers, Verdicts
from src.skills import cooking_skill
from src.tools.editorial import NUMBERS
from src.tools.recipe_faq import FAQ_POLICY_VERSION, cache_path
from src.tools.validation import unsafe_change
from src.utils.text import _words

logger = logging.getLogger(__name__)
THRESHOLD = 80.0
DUPLICATE_SIMILARITY = 0.80
TARGETS = dict(substitution=2, technique=2, simplification=2, troubleshooting=2,
               doneness=1, preparation_storage=1)
SOURCE_PRIORITY = {'source_recipe': 0, 'culinary_knowledge': 1, 'comparable_recipe': 2}
SENSITIVE_ADVICE = re.compile(r'\b(?:infants?|toddlers?|babies|baby|pregnan\w*|allerg\w*|food poison\w*)\b', re.I)
HEALTH_CLAIM = re.compile(r'\b(?:aid(?:s|ing)? digestion|improv(?:e|es|ing) digestion|treats? indigestion|lowers? blood pressure)\b', re.I)
MIXED_MILESTONES = re.compile(r'fully cooked.{0,50}(?:ready to )?flip|flip.{0,50}fully cooked', re.I)


def generate(schema, skill, task, data):
    return structured(
        schema, task=task, ingestion=True,
        options={'temperature': 0, 'num_ctx': 32768, 'num_predict': 6500},
        messages=[
            {'role': 'system', 'content': cooking_skill(skill)},
            {'role': 'user', 'content': json.dumps(data, ensure_ascii=False, separators=(',', ':'))},
        ],
    )


def recipe_context(recipe, listing, methods):
    article = cached_page(recipe)
    if article is None:
        raise ValueError('A cached publisher article is required.')
    extras = listing.detail.get('extras', {})
    source = listing.detail['source']
    blocks = [{'id': f'A{i}', 'kind': 'source_recipe', 'source': source, 'title': block['heading'],
               'text': block['text']} for i, block in enumerate(article[0].blocks.values(), 1)
              if block['kind'] != 'image' and block['text'].strip()]
    for step in recipe.instructions:
        blocks.append({'id': f'S{step.step_id}', 'kind': 'source_recipe', 'source': source,
                       'title': f'Cooking step {step.step_id}',
                       'text': ' '.join(filter(None, [step.action, step.duration,
                           *step.monitoring_checks, *step.conditional_corrections,
                           *(c.completion_indicator for c in recipe.cooking_conditions if c.step_id == step.step_id)]))})
    for i, item in enumerate([*extras.get('faqs', []), *extras.get('pro_tips', [])], 1):
        blocks.append({'id': f'P{i}', 'kind': 'source_recipe', 'source': item['sources'][0]['url'],
                       'title': item.get('question') or 'Publisher tip',
                       'text': item.get('answer') or item['text']})
    for i, method in enumerate(methods, 1):
        if method.method_id != recipe.method_id:
            blocks.append({'id': f'M{i}', 'kind': 'source_recipe', 'source': source,
                           'title': method.method_name,
                           'text': ' '.join(step.action for step in method.instructions)})
    draft = recipe.model_dump(mode='json', exclude={
        'metadata': True, 'instructions': {'__all__': {'source_instruction_refs', 'article_sources'}},
    })
    return {
        'recipe': draft,
        'article': blocks,
        'publisher_faqs': [{'question': faq['question'], 'answer': faq['answer']} for faq in extras.get('faqs', [])],
        'pro_tips': [tip['text'] for tip in extras.get('pro_tips', [])],
        'alternatives': [{'method': method.method_name, 'instructions': [s.action for s in method.instructions]}
                         for method in methods if method.method_id != recipe.method_id],
    }, article[1]


def retrieve(client, catalog, rid, candidates, blocks):
    """Rank evidence per question, keeping each source type distinct."""
    article = [block for block in blocks if block['id'].startswith('A') and not block['text'].strip('. ').isdigit()]
    windows = []
    for i, block in enumerate(article):
        if i and block['title'] == article[i - 1]['title'] and (i % 2 == 0):
            continue
        nearby = []
        for part in article[i:i + 4]:
            if part['title'] != block['title']:
                break
            nearby.append(part['text'])
        windows.append({**block, 'text': ' '.join(nearby)})
    windows.extend(block for block in blocks if not block['id'].startswith('A'))
    queries = {i: instructed_query(settings.CULINARY_COLLECTION, item.question) for i, item in candidates.items()}
    article_text = {block['id']: f"{block['title'] or ''}\n{block['text'][:1300]}" for block in windows}
    vectors = unit_vectors([*queries.values(), *(item.question for item in candidates.values()), *article_text.values()])
    has_culinary = client.collection_exists(settings.CULINARY_COLLECTION)
    bundles = {}
    for i, item in candidates.items():
        vector = vectors[queries[i]]
        article_vector = vectors[item.question]
        words = set(_words(item.question)) - {'what', 'when', 'how', 'why', 'can', 'should', 'does', 'the', 'this', 'my', 'i', 'a', 'it', 'in', 'of', 'and', 'to', 'is', 'for'}

        def relevance(block):
            passage = article_text[block['id']]
            overlap = len(words & set(_words(passage))) / max(len(words), 1)
            return .65 * float(article_vector @ vectors[passage]) + .35 * overlap

        ordered = sorted(windows, key=relevance, reverse=True)
        step_ids = {f'S{sid}' for sid in item.relevant_step_ids}
        direct = [b for b in ordered if b['id'] in step_ids and relevance(b) >= .35][:1]
        evidence = sorted((direct + [b for b in ordered if b not in direct])[:4], key=relevance, reverse=True)
        if has_culinary:
            hits = client.query_points(settings.CULINARY_COLLECTION, query=vector.tolist(), limit=4).points
            evidence.extend({'id': f'K{n}', 'kind': 'culinary_knowledge',
                             'source': hit.payload.get('source'), 'title': hit.payload.get('title'),
                             'text': hit.payload['text'][:1600]}
                            for n, hit in enumerate(hits, 1) if hit.payload and hit.payload.get('text')
                            and hit.score >= .55 and words.intersection(_words(hit.payload['text'])))
        compare = max((key for key in catalog.recipes if key != rid and key in catalog.vectors),
                      key=lambda key: float(vector @ catalog.vectors[key]), default=None)
        if compare is not None:
            other = catalog.recipes[compare]
            steps = sorted(other.instructions, key=lambda step: len(words & set(_words(step.action))), reverse=True)
            evidence.append({'id': 'C1', 'kind': 'comparable_recipe', 'source': other.metadata.source,
                             'title': other.recipe.name, 'text': ' '.join(s.action for s in steps[:2])[:1000]})
        bundles[i] = [{**b, 'text': b['text'][:1100]} for b in evidence]
    return bundles


def select_faqs(accepted, vectors, existing):
    choices = []
    counts = dict.fromkeys(TARGETS, 0)
    for fill in (False, True):
        for item in sorted(accepted, key=lambda entry: entry['quality_score'], reverse=True):
            if len(choices) == 10:
                return choices
            if not fill and counts[item['category']] >= TARGETS[item['category']]:
                continue
            vector = vectors[item['question']]
            if any(float(vector @ vectors[q]) >= DUPLICATE_SIMILARITY
                   for q in [*existing, *(entry['question'] for entry in choices)]):
                continue
            choices.append(item)
            counts[item['category']] += 1
    return choices


def evidence_for(draft, bundle):
    indexed = {source['id']: source for source in bundle}
    if not set(draft.evidence_ids) <= indexed.keys() or unsafe_change(draft.answer):
        return []
    cited = [indexed[ref] for ref in dict.fromkeys(draft.evidence_ids)]
    support = ' '.join(source.get('text', '') for source in cited)
    if not set(NUMBERS.findall(draft.answer)) <= set(NUMBERS.findall(support)):
        return []
    return sorted(cited, key=lambda source: SOURCE_PRIORITY[source['kind']])


def display_phase(item):
    if item.category == 'preparation_storage':
        if re.search(r'\b(?:leftovers?|reheat\w*)\b', item.question, re.I):
            return 'completion'
        if item.display_phase == 'completion' and not re.search(r'\b(?:batter|dough|before|ahead)\b', item.question, re.I):
            return 'completion'
        return 'overview'
    if item.category in {'substitution', 'technique'}:
        return 'customization'
    return 'cooking' if item.relevant_step_ids else 'overview'


def draft_questions(client, catalog, rid, recipe, context):
    print(f'{recipe.recipe.name}: generating candidates', flush=True)
    background = []
    if client.collection_exists(settings.CULINARY_COLLECTION):
        hits = search(client, settings.CULINARY_COLLECTION,
                      f'{recipe.recipe.name}: {"; ".join(step.action for step in recipe.instructions[:4])}', k=2)
        background = [hit.payload['text'][:1500] for hit in hits if hit.payload and hit.payload.get('text')]
    generated = generate(Candidates, 'recipe_faq_generation', 'faq_candidates', {
        'task': 'Generate 15–20 candidate questions.',
        'target_final_distribution': TARGETS, 'culinary_background': background, **context,
    })
    steps = {step.step_id for step in recipe.instructions}
    ingredients = {ingredient.name.casefold(): ingredient.name for ingredient in recipe.ingredients}
    candidates = {}
    seen = {faq['question'].casefold() for faq in context['publisher_faqs']}
    for i, item in enumerate(generated.questions, 1):
        key = item.question.casefold()
        if key in seen or unsafe_change(item.question) or SENSITIVE_ADVICE.search(item.question) or MIXED_MILESTONES.search(item.question):
            continue
        item.relevant_step_ids = list(dict.fromkeys(s for s in item.relevant_step_ids if s in steps))
        item.relevant_ingredients = list(dict.fromkeys(ingredients[n.casefold()] for n in item.relevant_ingredients
                                                       if n.casefold() in ingredients))
        item.display_phase = display_phase(item)
        seen.add(key)
        candidates[i] = item
    evidence = retrieve(client, catalog, rid, candidates, context['article']) if candidates else {}
    questions = [{'id': i, **item.model_dump(), 'evidence': evidence[i]} for i, item in candidates.items()]
    print(f'{recipe.recipe.name}: answering {len(questions)} candidates', flush=True)
    drafts = generate(DraftAnswers, 'recipe_faq_generation', 'faq_answers', {
        'task': 'Answer only questions with sufficient evidence.',
        'recipe': context['recipe'], 'questions': questions,
    }).answers if questions else []
    valid = {}
    for draft in drafts:
        if (draft.id in evidence and not SENSITIVE_ADVICE.search(draft.answer) and not HEALTH_CLAIM.search(draft.answer)
                and (cited := evidence_for(draft, evidence[draft.id]))):
            valid.setdefault(draft.id, (draft, cited))
    return {
        'candidate_count': len(generated.questions),
        'draft_count': len(drafts),
        'candidates': [{'id': i, **item.model_dump()} for i, item in candidates.items()],
        'drafts': [{'answer': draft.model_dump(), 'evidence': cited} for draft, cited in valid.values()],
    }


def build_recipe(client, catalog, rid, threshold=THRESHOLD):
    recipe = catalog.recipes[rid]
    listing = catalog.listings[rid]
    methods = catalog.cooking_methods.get(rid, [])
    context, page_hash = recipe_context(recipe, listing, methods)
    signature = [FAQ_POLICY_VERSION, settings.INGESTION_LLM_MODEL, settings.EMBEDDING_MODEL, threshold,
                 recipe_fingerprint(recipe), page_hash, sha256(json.dumps(context, sort_keys=True).encode()).hexdigest(),
                 *(sha256(cooking_skill(name).encode()).hexdigest()
                   for name in ('recipe_faq_generation', 'recipe_faq_review'))]
    path = cache_path(rid)
    try:
        old = json.loads(path.read_text())
        if old['signature'] == signature:
            return len(old['entries'])
    except (OSError, KeyError, ValueError, TypeError):
        pass
    # Changing the threshold or reviewer prompt only requires another review pass.
    stage_key = signature[:3] + signature[4:-1]
    stage_path = path.with_suffix('.drafts.json')
    try:
        checkpoint = json.loads(stage_path.read_text())
        stage = checkpoint['stage'] if checkpoint['signature'] == stage_key else None
    except (OSError, KeyError, ValueError, TypeError):
        stage = None
    if stage is None:
        stage = draft_questions(client, catalog, rid, recipe, context)
        save(stage_path, json.dumps({'signature': stage_key, 'stage': stage}, ensure_ascii=False))
    candidates = {row['id']: Candidate.model_validate(row) for row in stage['candidates']}
    valid = {}
    for row in stage['drafts']:
        draft = DraftAnswer.model_validate(row['answer'])
        if (draft.id in candidates and not SENSITIVE_ADVICE.search(draft.answer) and not HEALTH_CLAIM.search(draft.answer)
                and (cited := evidence_for(draft, row['evidence']))):
            valid.setdefault(draft.id, (draft, cited))
    print(f'{recipe.recipe.name}: reviewing {len(valid)} supported drafts', flush=True)
    reviews = generate(Verdicts, 'recipe_faq_review', 'faq_review', {
        'recipe': context['recipe'],
        'items': [{'id': i, **candidates[i].model_dump(), 'answer': draft.answer,
                   'inferred': draft.inferred, 'evidence': cited}
                  for i, (draft, cited) in valid.items()],
    }).reviews if valid else []
    audit = [{'id': i, 'question': candidates[i].question, 'answer': draft.answer, 'evidence': cited}
             for i, (draft, cited) in valid.items()]
    verdict_counts = Counter(review.id for review in reviews)
    accepted = []
    for review in reviews:
        if (review.id not in valid or verdict_counts[review.id] != 1
                or review.safety != 'pass' or review.support != 'grounded' or review.score < threshold):
            continue
        draft, cited = valid.pop(review.id)
        accepted.append({**candidates[review.id].model_dump(), 'answer': draft.answer,
                         'evidence_type': cited[0]['kind'], 'inferred': draft.inferred,
                         'quality_score': review.score,
                         'sources': [{k: v for k, v in source.items() if k not in {'text', 'id'}} for source in cited]})
    publisher = [faq['question'] for faq in context['publisher_faqs']]
    vectors = unit_vectors([*publisher, *(entry['question'] for entry in accepted)])
    entries = select_faqs(accepted, vectors, publisher)
    vectors_by_step = unit_vectors([step.action for step in recipe.instructions]) if entries else {}
    for entry in entries:
        vector = vectors[entry['question']]
        entry['vector'] = vector.tolist()
        entry['step_scores'] = {str(step.step_id): float(vector @ vectors_by_step[step.action])
                                for step in recipe.instructions}
    save(path, json.dumps({
        'signature': signature,
        'source': recipe.metadata.source, 'revision': recipe.metadata.revision_id,
        'recipe_fingerprint': recipe_fingerprint(recipe), 'method': recipe.method_id,
        'publisher': listing.detail.get('credit'), 'embedding_model': settings.EMBEDDING_MODEL,
        'entries': entries, 'candidate_count': stage['candidate_count'],
        'candidates': [{'id': i, **candidate.model_dump()} for i, candidate in candidates.items()],
        'draft_count': stage['draft_count'],
        'audit': audit,
        'reviews': [review.model_dump() | {'question': candidates[review.id].question}
                    for review in reviews if review.id in candidates],
    }, ensure_ascii=False))
    return len(entries)


def copy_culinary_index(source, target):
    """Release the shared on-disk Qdrant lock before running long local generations."""
    name = settings.CULINARY_COLLECTION
    if not source.collection_exists(name):
        return
    vectors = source.get_collection(name).config.params.vectors
    target.create_collection(collection_name=name, vectors_config=vectors)
    offset = None
    while True:
        rows, offset = source.scroll(name, limit=128, offset=offset, with_payload=True, with_vectors=True)
        if rows:
            target.upsert(name, [models.PointStruct(id=row.id, vector=row.vector, payload=row.payload)
                                 for row in rows])
        if offset is None:
            break


def has_publisher_faqs(catalog, recipe_id):
    listing = catalog.listings.get(recipe_id)
    extras = (listing.detail.get('extras') or {}) if listing else {}
    return bool(extras.get('faqs'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe-id', action='append', default=[])
    parser.add_argument('--limit', type=int)
    parser.add_argument('--min-score', type=float, default=THRESHOLD)
    parser.add_argument('--include-publisher-faqs', action='store_true',
                        help='Generate additional FAQs for recipes that already have publisher FAQs.')
    args = parser.parse_args()
    if settings.INGESTION_LLM_PROVIDER != 'ollama':
        parser.error('FAQ bulk generation uses the local Ollama ingestion provider.')
    if not 0 <= args.min_score <= 100 or (args.limit is not None and args.limit < 1):
        parser.error('Expected a score in [0, 100] and a positive limit.')
    failures = total = 0
    with closing(QdrantClient(':memory:')) as client:
        with closing(open_client()) as source:
            catalog = load_catalog(source)
            copy_culinary_index(source, client)
        catalog.client = client
        ids = args.recipe_id or sorted(catalog.recipes, key=lambda rid: (
            bool(catalog.listings[rid].detail.get('extras', {}).get('faqs')),
            (catalog.recipes[rid].recipe.name or '').casefold(),
        ))
        unknown = set(ids) - catalog.recipes.keys()
        if unknown:
            parser.error(f'Unknown recipe IDs: {", ".join(sorted(unknown))}')
        if not args.include_publisher_faqs:
            publisher_count = sum(has_publisher_faqs(catalog, rid) for rid in ids)
            ids = [rid for rid in ids if not has_publisher_faqs(catalog, rid)]
            print(f'Skipping {publisher_count} recipes that already have publisher FAQs.', flush=True)
        ids = ids[:args.limit]
        for rid in ids:
            try:
                count = build_recipe(client, catalog, rid, args.min_score)
            except (ValueError, ConnectionError, OSError):
                logger.exception('FAQ generation failed for %s', rid)
                failures += 1
                continue
            total += count
            print(f"{rid} {catalog.recipes[rid].recipe.name}: {count} validated answers", flush=True)
    print(f'{total} accepted FAQs across {len(ids) - failures}/{len(ids)} recipes.', flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
