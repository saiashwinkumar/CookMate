from unittest.mock import patch
from contextlib import closing

import numpy as np
from qdrant_client import QdrantClient

from src.api.service import Sessions
from src.retrieval.catalog import RecipeCatalog
from src.schemas.events import UserEvent
from src.tools.ingredients import ingredient_groups
from src.workflows import open_session_graph
from tests.fixtures import _version_example


def test_source_backed_ingredient_groups():
    recipe, _ = _version_example()
    base = recipe.ingredients[0]
    recipe.ingredients = [
        base.model_copy(update={'ingredient_id': 1, 'name': 'rice', 'optionality': None}),
        base.model_copy(update={'ingredient_id': 2, 'name': 'oil (or ghee)', 'optionality': False}),
        base.model_copy(update={'ingredient_id': 3, 'name': 'coriander', 'optionality': True}),
        base.model_copy(update={'ingredient_id': 4, 'name': 'water (or add as required)', 'optionality': None}),
    ]
    groups = ingredient_groups(recipe)
    assert [row['ingredient_id'] for row in groups['essential']] == [1, 4]
    assert [row['ingredient_id'] for row in groups['substitutable']] == [2]
    assert 'ghee' in groups['substitutable'][0]['remarks'][0]
    assert [row['ingredient_id'] for row in groups['optional']] == [3]
    reviewed = ingredient_groups(recipe, {('rice', 'quinoa'): 'Use the reviewed cooking method.'})
    assert 'quinoa' in reviewed['substitutable'][0]['remarks'][0]


def test_seeded_home_picks_follow_owner_across_threads_and_restart(tmp_path):
    recipe, _ = _version_example()
    catalog = RecipeCatalog(recipes={i: recipe for i in range(8)},
                            vectors={i: np.eye(8)[i] for i in range(8)})
    path = tmp_path / 'sessions.sqlite'
    with open_session_graph(catalog, path) as graph:
        service = Sessions(graph, catalog, path)
        first = service.create('guest/a')
        second = service.create('guest/a')
        assert first.recommendations == second.recommendations
        browse = service.event(first.session_id, 'guest/a', first.revision, 'browse', UserEvent(event='browse_recipes'))
        home = service.event(first.session_id, 'guest/a', browse.revision, 'home', UserEvent(event='load_home'))
        assert home.recommendations == first.recommendations
        other = service.create('guest/b')
        assert service.snapshot(other.session_id).values['recommendation_seed'] != service.snapshot(first.session_id).values['recommendation_seed']
    with open_session_graph(catalog, path) as graph:
        service = Sessions(graph, catalog, path)
        assert service.get(first.session_id, 'guest/a').recommendations == first.recommendations
        assert service.create('guest/a').recommendations == first.recommendations


def test_overview_chat_and_unanswered_question_gate(tmp_path):
    from fastapi import HTTPException
    import pytest
    recipe, _ = _version_example()
    catalog = RecipeCatalog(recipes={42: recipe}, vectors={42: np.array([1., 0.])})
    with closing(QdrantClient(':memory:')) as client, open_session_graph(catalog, tmp_path / 'graph.sqlite') as graph, patch('src.workflows.events.search', return_value=[]):
        catalog.client = client
        service = Sessions(graph, catalog, tmp_path / 'graph.sqlite')
        view = service.create('owner')
        def send(event, **payload):
            nonlocal view
            view = service.event(view.session_id, 'owner', view.revision, str(view.revision), UserEvent(event=event, payload=payload))
            return view
        send('select_recipe', recipe_id=42)
        assert view.conversation == []
        before = view.recipe.model_dump()
        with patch('src.agents.review.AgentTools.cooking_guidance', return_value={'answer':'Use the source technique.', 'sources':[], 'answerable':True}):
            send('question', message='How should I prepare this?')
        assert view.phase == 'recipe_review' and view.recipe.model_dump() == before
        assert [m.role for m in view.conversation] == ['user', 'assistant']
        send('accept_recipe')
        with patch('src.agents.review.AgentTools.cooking_guidance', return_value={'answer':'Use the source quantities.', 'sources':[], 'answerable':True}):
            send('question', message='Which quantities should I use?')
        assert view.phase == 'serving_selection'
        send('set_servings', servings=4)
        ref = {'recipe_id':42, 'version':view.version}
        send('confirm_checklist', **ref)
        send('start_cooking', **ref)
        count = len(view.conversation)
        assert count == 4  # Checklist and cooking narration never enter chat.
        step = view.cooking['current_step']
        with patch('src.agents.review.AgentTools.cooking_intent', side_effect=ValueError('invalid provider output')):
            send('user_message', message='A question the model cannot answer')
        assert view.response.type == 'text' and 'reliable answer' in view.response.message
        assert view.pending_question and 'cancel' in view.response.available_actions
        assert 'complete_step' not in view.response.available_actions
        assert len(view.conversation) == count + 2
        with pytest.raises(HTTPException) as exc:
            send('complete_step', step_id=step)
        assert exc.value.status_code == 409
        send('cancel')
        assert not view.pending_question and view.cooking['current_step'] == step
        assert len(view.conversation) == count + 2
        with patch('src.agents.review.AgentTools.cooking_guidance', return_value={'answer':'Please specify the ingredient.', 'sources':[], 'answerable':False}):
            send('question', message='An unsupported question')
        assert view.pending_question and 'complete_step' not in view.response.available_actions
        with patch('src.agents.review.AgentTools.cooking_guidance', return_value={'answer':'Follow this source step.', 'sources':[], 'answerable':True}):
            send('question', message='A clarified question')
        assert not view.pending_question and 'complete_step' in view.response.available_actions
        before_chat = view.conversation
        send('complete_step', step_id=step)
        assert view.conversation == before_chat
