from contextlib import closing
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import pytest
from qdrant_client import QdrantClient
from fastapi import HTTPException
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.service import Sessions
from src.ingestion.india import read_manifest, normalize, document, procedure
from src.retrieval.catalog import load_catalog, RecipeCatalog
from src.retrieval.qdrant import index_docs
from src.schemas.search import RecipeSearchCriteria
from src.workflows import open_session_graph
from tests.fixtures import _version_example
from cookmate_india.import_local import CACHE
from cookmate_schema import StructuredRecipe


def test_manifest_and_source_prose():
    rows = read_manifest()
    assert len(rows) == 200
    assert sum(r['source'] == 'Swasthi' for r in rows) == 100
    assert sum(r['source'] == 'Dassana' for r in rows) == 100
    assert len({r['id'] for r in rows}) == len({r['url'] for r in rows}) == 200
    raw={'title':'Roti Recipe','instructions_list':['Making dough','Make a soft dough','Put the dough in a pressure cooker','Roll out each roti.','Serving Suggestions','Serve hot.','You can also serve it with dal.']}
    actions,notes=procedure(raw)
    assert actions == ['Make a soft dough','Put the dough in a pressure cooker','Roll out each roti.','Serve hot.']
    assert 'Making dough' in notes


@pytest.fixture
def india(tmp_path):
    from src.config import settings
    rows = read_manifest()
    selected=[rows[0],rows[100]]
    client=QdrantClient(':memory:')
    docs=[]
    for row in selected:
        path=CACHE/'cards'/(row['id']+'.json')
        if not path.exists(): pytest.skip('Run the two-recipe authorized ingestion sample first.')
        raw=json.loads(path.read_text()); recipe=normalize(row,raw)
        assert all(step.action in raw['instructions_list'] for step in recipe.instructions)
        assert all(len(step.action.split()) > 1 for step in recipe.instructions)
        docs.append(document(row,recipe,raw))
    vectors=[np.eye(2,1024,dtype=float)[i].tolist() for i in range(2)]
    with patch('src.retrieval.qdrant.embed',return_value=vectors) as embed:
        index_docs(client,settings.INDIA_RECIPE_COLLECTION,docs)
        assert embed.call_count == 1
    with patch('src.retrieval.qdrant.embed',side_effect=AssertionError), patch('src.ingestion.india.prepare',side_effect=AssertionError):
        index_docs(client,settings.INDIA_RECIPE_COLLECTION,docs)
        catalog=load_catalog(client)
        assert len(catalog.recipes)==2
        from src.retrieval.listings import load_listings
        with patch.object(client, 'scroll', side_effect=AssertionError('No historical fallback')):
            load_listings(client, catalog)
        assert set(catalog.listings) == {r['id'] for r in selected}
    yield catalog,client,selected,vectors
    client.close()


def test_indian_catalog_api_journey_and_search(india,tmp_path):
    catalog,client,rows,vectors=india
    ids={r['id'] for r in rows}
    with open_session_graph(catalog,tmp_path/'sessions.sqlite') as graph:
        app.state.sessions=Sessions(graph,catalog,tmp_path/'sessions.sqlite');app.state.secret='test-only'
        http=TestClient(app,headers={'Authorization':'Bearer test-only','X-CookMate-Owner':'test/a'})
        view=http.post('/api/cookmate/sessions').json(); uri='/api/cookmate/sessions/'+view['session_id']
        assert {r['recipe_id'] for r in view['recommendations']} <= ids
        def send(event,**payload):
            nonlocal view
            r=http.post(uri+'/events',headers={'Idempotency-Key':str(view['revision']),'X-Expected-Revision':str(view['revision'])},json={'event':event,'payload':payload})
            assert r.status_code==200,r.text
            view=r.json();assert view['response']['type']!='error',view['response']
        send('browse_recipes');assert {r['recipe_id'] for r in view['recommendations']}==ids
        with patch('src.workflows.discovery.parse_search',return_value=RecipeSearchCriteria(semantic_query='creamy tomato butter gravy paneer curry')),patch('src.retrieval.embeddings.embed_query',return_value=vectors[0]):
            send('search_recipes',query='creamy tomato butter gravy paneer curry')
        assert view['recommendations'][0]['recipe_id']==rows[0]['id']
        send('select_recipe',recipe_id=rows[0]['id'])
        decision={'decision':{'intent':'modify_recipe','requires_clarification':False,
                  'operations':[{'operation':'update_ingredient_quantity','ingredient':'oil','quantity':'3/4'}]}}
        with patch('src.agents.review.AgentTools._chat',return_value=json.dumps(decision)):
            send('user_message',message='Use three quarters of a tablespoon of oil.')
        assert view['response']['type']=='modification_proposal'
        send('accept_proposal',proposal_id=view['pending_proposal']['proposal_id'])
        assert view['recipe']['ingredients'][0]['quantity']=='3/4'
        send('undo');send('redo')
        send('accept_recipe');send('set_servings',servings=2)
        assert any('1/2 cup cold water' in step['action'] for step in view['recipe']['instructions'])
        ref={'recipe_id':view['recipe_id'],'version':view['version']}
        send('confirm_checklist',**ref);send('start_cooking',**ref)
        while view['phase']=='cooking':send('complete_step',step_id=view['cooking']['current_step'])
        send('submit_feedback',rating=5)
        assert len(http.get('/api/cookmate/library').json()['recipes'])==2
        assert http.get('/api/cookmate/recipes',params={'recipe_id':rows[0]['id']}).json()['instructions']
        http.close()


def test_old_sessions_and_saved_versions_are_archived(india,tmp_path):
    from src.workflows import initialise_session,invoke_event
    catalog,client,rows,vectors=india
    recipe,_=_version_example();old=RecipeCatalog(recipes={42:recipe},vectors={42:np.array([1.,0.])})
    path=tmp_path/'sessions.sqlite'
    with open_session_graph(old,path) as graph:
        service=Sessions(graph,old,path);created=service.create('owner')
        from src.schemas.events import UserEvent
        view=service.event(created.session_id,'owner',created.revision,'select',UserEvent(event='select_recipe',payload={'recipe_id':42}))
        service.catalog=catalog
        with pytest.raises(HTTPException) as exc:service.get(view.session_id,'owner')
        assert exc.value.status_code==409
        assert service.library('owner')['sessions']==[]
        assert len(service.library('owner')['recipes'])==2
