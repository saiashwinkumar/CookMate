from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from src.api.service import Sessions
from src.ingestion.guided import RecipePreparationError, prepare_recipe, unitools_recipe, validate_ready
from src.retrieval.listings import load_listings
from src.tools.edits import scale_servings
from src.tools.validation import ScalingReviewRequired
from src.workflows import open_session_graph
from src.workflows.events import EventError
from tests.catalog import catalog_snapshot
from tests.fixtures import _version_example


def test_all_structured_sources_convert_without_generation():
    with catalog_snapshot() as catalog, patch('src.ingestion.guided.extract_recipe', side_effect=AssertionError):
        load_listings(catalog.client, catalog)
        rows = [row for row in catalog.listings.values() if row.document.get('recipe')]
        assert len(rows) == 501
        for row in rows:
            result = validate_ready(unitools_recipe(row.document))
            source = row.document['recipe']
            assert result.recipe.name == source['name']['en']
            assert len(result.ingredients) == len(source['ingredients'])
            assert [s.action for s in result.instructions] == [s['text']['en'] for s in source['steps']]
            assert result.recipe.servings == str(source['baseServings'])
            assert result.metadata.source == row.document['source']
            assert len({i.ingredient_id for i in result.ingredients}) == len(result.ingredients)
            assert [i.scaling for i in result.ingredients] == [i['scaling'] for i in source['ingredients']]
            from src.tools.history import RecipeHistory
            from src.tools.sessions import start_session
            history = RecipeHistory(result, recipe_id=row.recipe_id)
            history.approve(expected_version=history.current_version)
            session = start_session(history)
            assert session.status == 'in_progress' and session.current_step == 1


def test_source_scaling_and_qualitative_quantities_are_preserved():
    with catalog_snapshot() as catalog:
        load_listings(catalog.client, catalog)
        source = catalog.listings['unitools:spaghetti-carbonara'].document
        recipe = unitools_recipe(source)
        salt = next(i for i in recipe.ingredients if i.name == 'Salt for the water')
        assert salt.quantity == 'to taste' and salt.unit is None
        assert scale_servings(recipe, 2) == recipe
        with pytest.raises(ScalingReviewRequired, match='special scaling'):
            scale_servings(recipe, 4)
        for item in recipe.ingredients:
            item.scaling = 'fixed' if item is recipe.ingredients[0] else 'linear'
        scaled = scale_servings(recipe, 4)
        assert scaled.ingredients[0].quantity == recipe.ingredients[0].quantity
        assert scaled.ingredients[1].quantity == '200'


def test_text_preparation_cache_restart_invalidation_and_failure(tmp_path):
    with catalog_snapshot() as catalog:
        load_listings(catalog.client, catalog)
        catalog.guided_cache = tmp_path
        recipe, _ = _version_example()
        with patch('src.ingestion.guided.extract_recipe', return_value=recipe) as extract:
            with ThreadPoolExecutor(2) as pool:
                results = list(pool.map(lambda _: prepare_recipe(catalog, 7980), range(2)))
            assert extract.call_count == 1
            assert results[0] == results[1]
            assert list(tmp_path.glob('*.json'))
        del catalog.recipes[7980]
        with patch('src.ingestion.guided.extract_recipe', side_effect=AssertionError):
            assert prepare_recipe(catalog, 7980) == recipe
        del catalog.recipes[7980]
        next(tmp_path.glob('*.json')).write_text('invalid cache')
        with patch('src.ingestion.guided.extract_recipe', return_value=recipe) as extract:
            assert prepare_recipe(catalog, 7980) == recipe
            assert extract.call_count == 1
        del catalog.recipes[7980]
        catalog.listings[7980].document = {**catalog.listings[7980].document, 'revision_id': 'new-revision'}
        with patch('src.ingestion.guided.extract_recipe', side_effect=ConnectionError):
            with pytest.raises(RecipePreparationError, match='temporarily unavailable'):
                prepare_recipe(catalog, 7980)
        assert 7980 not in catalog.recipes
        incomplete = recipe.model_copy(deep=True)
        incomplete.instructions = []
        with patch('src.ingestion.guided.extract_recipe', return_value=incomplete):
            with pytest.raises(RecipePreparationError, match='complete cooking recipe'):
                prepare_recipe(catalog, 7980)
        assert 7980 not in catalog.recipes


def test_dynamic_http_cooking_and_restart(tmp_path):
    path = tmp_path / 'sessions.sqlite'
    with catalog_snapshot() as catalog:
        load_listings(catalog.client, catalog)
        catalog.guided_cache = tmp_path / 'recipes'
        with open_session_graph(catalog, path) as graph:
            app.state.sessions = Sessions(graph, catalog, path)
            app.state.secret = 'test-only'
            client = TestClient(app, headers={'Authorization': 'Bearer test-only', 'X-CookMate-Owner': 'test/a'})
            view = client.post('/api/cookmate/sessions').json()
            uri = '/api/cookmate/sessions/' + view['session_id']
            def send(event, **payload):
                nonlocal view
                response = client.post(uri + '/events', headers={
                    'Idempotency-Key': str(view['revision']), 'X-Expected-Revision': str(view['revision'])},
                    json={'event': event, 'payload': payload})
                assert response.status_code == 200, response.text
                view = response.json()
                assert view['response']['type'] != 'error', view['response']
            rid = 'unitools:spaghetti-carbonara'
            assert rid not in catalog.recipes
            with patch('src.ingestion.guided.extract_recipe', side_effect=AssertionError):
                send('select_recipe', recipe_id=rid)
            assert view['recipe_id'] == rid and len(view['recipe']['instructions']) == 6
            send('accept_recipe')
            previous = view
            rejected = client.post(uri + '/events', headers={
                'Idempotency-Key': str(view['revision']), 'X-Expected-Revision': str(view['revision'])},
                json={'event': 'set_servings', 'payload': {'servings': 4}}).json()
            assert rejected['response']['type'] == 'error'
            assert 'special scaling' in rejected['response']['message']
            assert rejected['recipe'] == previous['recipe']
            view = rejected
            send('set_servings', servings=2)
            ref = {'recipe_id': rid, 'version': view['version']}
            send('confirm_checklist', **ref)
            send('start_cooking', **ref)
            first = view['cooking']['current_step']
            send('start_timer', step_id=first, seconds=60)
            send('pause_cooking')
            client.close()
        with open_session_graph(catalog, path) as graph:
            service = Sessions(graph, catalog, path)
            restored = service.get(view['session_id'], 'test/a')
            assert restored.model_dump(mode='json') == view
            assert restored.cooking['status'] == 'paused'
            assert restored.recipe_id == rid


def test_failed_dynamic_selection_keeps_confirmed_recipe(tmp_path):
    with catalog_snapshot() as catalog:
        load_listings(catalog.client, catalog)
        catalog.guided_cache = tmp_path / 'recipes'
        with open_session_graph(catalog, tmp_path / 'sessions.sqlite') as graph:
            from src.workflows import initialise_session, invoke_event
            cfg = initialise_session(graph)
            invoke_event(graph, cfg, 'select_recipe', recipe_id=7281)
            # Alternative selection is allowed only for displayed alternatives.
            # Discovery failure preserves the entire confirmed discovery snapshot.
            other = initialise_session(graph)
            previous = graph.get_state(other).values
            with patch('src.ingestion.guided.extract_recipe', side_effect=ConnectionError):
                response = invoke_event(graph, other, 'select_recipe', recipe_id=7980)
            state = graph.get_state(other).values
            assert response['type'] == 'error'
            assert state['phase'] == previous['phase']
            assert state['recipe_history'] == previous['recipe_history']
            assert state['recommendations'] == previous['recommendations']
