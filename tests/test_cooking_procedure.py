"""Regression coverage for source step IDs, method switching and stale assistance."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cookmate_india.import_local import CACHE
from src.api.service import Sessions
from src.config import settings
from src.ingestion.extras import load_saved_extras
from src.ingestion.india import prepare, read_manifest
from src.ingestion.procedure import ProcedureSelection, normalize_methods
from src.ingestion.step_context import build_associations, step_assistance
from src.retrieval.catalog import RecipeCatalog
from src.schemas.events import UserEvent
from src.tools.glossary import terms_in
from src.workflows import open_session_graph

POTATOES = '69beb2f6-de93-5cd1-a0fe-c66cc5671888'
LEMON_RICE = '1c5bfec5-d221-51fc-90c3-c5f0cae41721'
BEETROOT = '18fbc305-c3fb-554d-9692-76667f549d77'


def test_headings_and_non_cooking_guidance_are_not_actions():
    from src.ingestion.india import normalize
    row = {'title': 'Test beetroot chutney', 'url': 'https://example.com/chutney',
           'revision_id': 'source-1', 'ingredients': ['1 beetroot'], 'yield_text': '2'}
    raw = {'title': row['title'], 'instructions_list': [
        'Prep', 'Peel and grate the beetroot.', 'Sautéing spices, beets',
        'Heat the pan and cook the beetroot until soft.', 'Tempering',
        'Heat the mustard seeds in oil and pour over the beetroot.',
        'Serve with dosa. It also goes well with idli.',
        'This beetroot chutney pairs nicely with rice.',
        'I recommend to use up the chutney today. Store leftovers in the fridge.',
    ]}
    base = normalize(row, raw)
    method, = normalize_methods(base, raw)
    assert len(method.instructions) == 3
    assert [step.step_id for step in method.instructions] == [2, 4, 6]
    assert len(method.serving_guidance) == 2
    assert len(method.storage_guidance) == 1


def test_beetroot_uses_full_article_words_and_all_process_photos(tmp_path, monkeypatch):
    from src.ingestion.article_procedure import cached_page
    from src.ingestion.procedure import _normalize_source
    from src.ingestion.extras import build_extras
    row, base, raw = recipe_card(BEETROOT)
    article = cached_page(base)
    if article is None:
        pytest.skip('The publisher HTML cache is unavailable.')
    method, = _normalize_source(base, raw, ProcedureSelection())
    assert len(method.instructions) == 13
    assert len(method.serving_guidance) == 2
    assert len(method.storage_guidance) == 1
    assert all(step.article_sources for step in method.instructions)
    assert all(ref.quote == article[0].blocks[ref.block_id]['text']
               for step in method.instructions for ref in step.article_sources)
    assert '1 teaspoon urad dal' in method.instructions[1].action
    assert '1 teaspoon chana dal' in method.instructions[1].action
    assert '6 to 7 curry leaves' in method.instructions[-2].action
    assert '1 to 2 tablespoons of water' in ' '.join(method.instructions[5].conditional_corrections)
    metadata = {'page_hash':article[1], 'fetched_at':'2026-12-27T00:00:00Z'}
    extras = build_extras(row, base, article[0], metadata)
    assert len(extras.step_images) == 17
    assert sum(image.purpose == 'step' for image in extras.step_images) == 15
    monkeypatch.setattr(settings, 'INDIA_CACHE_PATH', tmp_path)
    with patch('src.retrieval.embeddings.embed', side_effect=lambda texts: [[1., 0.] for _ in texts]):
        build_associations(row, [method], extras)
    assistance = [step_assistance(row['id'], method, step, method=method, verified_page_hash=extras.page_hash)
                  for step in method.instructions]
    assert sum(len(item.get('images', [])) for item in assistance) == 15
    assert any(len(item.get('images', [])) == 2 for item in assistance)


def test_model_classification_keeps_source_text_and_required_actions():
    from src.ingestion.india import normalize
    row = {'title': 'Test potatoes', 'url': 'https://example.com/potatoes',
           'revision_id': 'source-1', 'ingredients': ['2 potatoes'], 'yield_text': '2'}
    raw = {'title': row['title'], 'instructions_list': [
        'Cook the potatoes until tender.',
        'The potatoes need an occasional check.',
        'Should the potatoes become too dry, add a little water.',
        'When done, remove the potatoes from the heat.',
        'Check the potatoes, then pour them into a bowl.',
        'Serve the potatoes.',
    ]}
    base = normalize(row, raw)
    method, = normalize_methods(base, raw, ProcedureSelection(monitoring=[2], corrections=[3], doneness=[4]))
    assert [step.step_id for step in method.instructions] == [1, 4, 5]
    assert method.instructions[0].monitoring_checks == [raw['instructions_list'][1]]
    assert method.instructions[0].conditional_corrections == [raw['instructions_list'][2]]
    assert [ref.position for ref in method.instructions[0].source_instruction_refs] == [1, 2, 3]
    assert method.instructions[1].dependencies == [1]
    assert method.instructions[2].dependencies == [4]
    with pytest.raises(ValueError, match='classification references'):
        normalize_methods(base, raw, ProcedureSelection(monitoring=[99]))


def test_scaled_cooking_api_keeps_step_photos_and_cosine_tips(tmp_path, monkeypatch):
    from src.ingestion.article_procedure import cached_page
    from src.ingestion.procedure import _normalize_source
    from src.ingestion.extras import build_extras
    from src.retrieval.listings import IndexedRecipe
    from src.tools.summary import get_recipe_summary
    row, base, raw = recipe_card(BEETROOT)
    article = cached_page(base)
    if article is None:
        pytest.skip('The publisher HTML cache is unavailable.')
    method, = _normalize_source(base, raw, ProcedureSelection())
    extras = build_extras(row, base, article[0], {'page_hash':article[1], 'fetched_at':'2026-12-27T00:00:00Z'})
    monkeypatch.setattr(settings, 'INDIA_CACHE_PATH', tmp_path)
    with patch('src.retrieval.embeddings.embed', side_effect=lambda texts: [[1., 0.] for _ in texts]):
        build_associations(row, [method], extras)
    rid = row['id']
    card = {**get_recipe_summary(method), 'recipe_id':rid}
    listing = IndexedRecipe(rid, rid, settings.INDIA_RECIPE_COLLECTION, card,
                            {'extras':extras.model_dump(mode='json')}, {})
    catalog = RecipeCatalog(recipes={rid:method}, vectors={rid:np.ones(3)},
                            cooking_methods={rid:[method]}, listings={rid:listing}, discovery_vectors={rid:np.ones(3)})
    with open_session_graph(catalog, tmp_path/'sessions.sqlite') as graph, \
         patch('src.retrieval.embeddings.embed', side_effect=AssertionError('No cooking-time embedding')):
        service = Sessions(graph, catalog, tmp_path/'sessions.sqlite')
        view = service.create('guest')
        def send(event, **payload):
            nonlocal view
            view = service.event(view.session_id, 'guest', view.revision, str(view.revision),
                                 UserEvent(event=event,payload=payload))
            assert view.response.type != 'error', view.response.message
        send('select_recipe',recipe_id=rid)
        send('accept_recipe')
        send('set_servings',servings=6)
        send('confirm_checklist',recipe_id=rid,version=view.version)
        send('start_cooking',recipe_id=rid,version=view.version)
        assert view.servings == 6
        assert view.cooking['step_assistance']['portion_adjusted'] is True
        assert len(view.cooking['step_assistance']['images']) == 1
        assert any('Beets' in tip['text'] for tip in view.cooking['step_assistance']['tips'])
        assert all(tip['similarity'] >= .58 for tip in view.cooking['step_assistance']['tips'])


def recipe_card(recipe_id):
    if not (CACHE / 'cards' / f'{recipe_id}.json').exists():
        pytest.skip('The publisher recipe card cache is unavailable.')
    row = next(row for row in read_manifest() if row['id'] == recipe_id)
    return row, *prepare(row)


def test_potato_monitoring_and_correction_keep_primary_step_id():
    _, original, raw = recipe_card(POTATOES)
    base = next(step for step in original.instructions if 'Cover the pan with a lid' in step.action)
    normalized, = normalize_methods(original, raw)
    step = next(step for step in normalized.instructions if step.step_id == base.step_id)
    assert step.title == 'Cook the potatoes'
    assert {'pan', 'lid'} <= set(step.equipment)
    assert step.monitoring_checks == ['Do check when the potatoes are cooking.']
    assert 'water dries up' in step.conditional_corrections[0]
    assert [ref.position for ref in step.source_instruction_refs] == [14, 15, 16]
    assert not any(s.action.startswith('Do check') for s in normalized.instructions)
    condition = next(item for item in normalized.cooking_conditions if item.step_id == step.step_id)
    assert condition.flame_intensity == 'low to medium-low heat'
    assert condition.completion_indicator == 'till they are almost done'
    assert normalized.serving_guidance[-1].quote.startswith('Serve Palak')
    assert any(term['term'] == 'Sauté' for term in terms_in('Sauté the leaves until they wilt.'))
    assert [term['term'] for term in terms_in('Deep-fry and simmer.')] == ['Deep-fry', 'Simmer']
    assert [term['term'] for term in terms_in('Tempering dark chocolate.')] == ['Temper chocolate']
    assert [term['term'] for term in terms_in('Prepare the tadka.')] == ['Temper spices']


def test_select_method_through_review_and_start_cooking(tmp_path):
    row, original, raw = recipe_card(LEMON_RICE)
    primary, alternate = normalize_methods(original, raw)
    rid = row['id']
    catalog = RecipeCatalog(recipes={rid: primary}, vectors={rid: np.ones(3)},
                            cooking_methods={rid: [primary, alternate]})
    with open_session_graph(catalog, tmp_path / 'sessions.sqlite') as graph:
        service = Sessions(graph, catalog, tmp_path / 'sessions.sqlite')
        view = service.create('guest')
        def send(event, **payload):
            nonlocal view
            view = service.event(view.session_id, 'guest', view.revision, str(view.revision),
                                 UserEvent(event=event, payload=payload))
            assert view.response.type != 'error', view.response.message
        send('select_recipe', recipe_id=rid)
        assert 'select_cooking_method' in view.response.available_actions
        assert len(view.cooking_methods) == 2
        send('select_cooking_method', recipe_id=rid, version=view.version, method_id=alternate.method_id)
        assert view.recipe.method_name == alternate.method_name
        assert view.recipe.instructions[0].step_id == alternate.instructions[0].step_id
        send('accept_recipe')
        send('set_servings', servings=int(original.recipe.servings.split()[0]))
        reference = {'recipe_id': rid, 'version': view.version}
        send('confirm_checklist', **reference)
        send('start_cooking', **reference)
        assert view.cooking['current_step'] == alternate.instructions[0].step_id
        assert 'select_cooking_method' not in view.response.available_actions


def test_tip_ranking_and_photo_association_after_a_merge(tmp_path, monkeypatch):
    from datetime import datetime, timezone
    from src.ingestion.extras import build_extras, parse_page
    row, original, raw = recipe_card(POTATOES)
    method, = normalize_methods(original, raw)
    step = next(s for s in method.instructions if s.title == 'Cook the potatoes')
    html = f'''<div class="entry-content"><h2>How to make the dish</h2>
    <p>{step.action}</p><figure><img src="/potatoes.jpg"></figure>
    <h2>Pro tips</h2><p>Cook the potatoes gently over low heat for an even result.</p>
    <p>Cook the potatoes with the lid in place.</p>
    <p>Cook the potatoes until tender.</p>
    <p>Blend the spinach with a little water.</p></div>'''
    extras = build_extras(row, original, parse_page(html, row['url']), {
        'page_hash': 'f'*64, 'fetched_at': datetime.now(timezone.utc).isoformat(),
    })
    monkeypatch.setattr(settings, 'INDIA_CACHE_PATH', tmp_path)
    with patch('src.retrieval.embeddings.embed', side_effect=lambda texts: [[1., 0.] for _ in texts]):
        build_associations(row, [method], extras)
    with patch('src.retrieval.embeddings.embed', side_effect=AssertionError('No cooking-time embedding')):
        assistance = step_assistance(row['id'], method, step, method=method, verified_page_hash=extras.page_hash)
        assert len(assistance['images']) == 1
        assert len(assistance['tips']) == 2
        assert all('potato' in tip['text'] for tip in assistance['tips'])
        from src.tools.edits import scale_servings
        scaled = scale_servings(method, 6)
        scaled_step = next(item for item in scaled.instructions if item.step_id == step.step_id)
        scaled_help = step_assistance(row['id'], scaled, scaled_step, method=method, verified_page_hash=extras.page_hash)
        assert scaled_help['portion_adjusted'] is True
        assert len(scaled_help['images']) == 1 and len(scaled_help['tips']) == 2
        assert step_assistance(row['id'], scaled, scaled_step, method=method, verified_page_hash=extras.page_hash,
                               available_equipment=['pan', 'lid'], unavailable_equipment=['oven'])['images']
        assert step_assistance(row['id'], scaled, scaled_step, method=method, verified_page_hash=extras.page_hash,
                               unavailable_equipment=['pan']) == {}
        assert step_assistance(row['id'], method, step, method=method, verified_page_hash='stale') == {}
        changed = method.model_copy(deep=True)
        changed.ingredients[0].name = 'Something else'
        assert step_assistance(row['id'], changed, step, method=method) == {}
        changed = method.model_copy(deep=True)
        changed.equipment = []
        assert step_assistance(row['id'], changed, step, method=method) == {}
        changed = method.model_copy(update={'method_id': 'alternate'})
        assert step_assistance(row['id'], changed, step, method=method) == {}
