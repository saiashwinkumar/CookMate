from itertools import combinations
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from src.api.main import app
from src.api.service import Sessions
from src.retrieval.listings import load_listings
from src.retrieval.ranking import random_diverse_ids
from src.workflows import open_session_graph
from tests.catalog import catalog_snapshot


def test_full_index_browse_random_diversity_and_reference_details(tmp_path):
    with catalog_snapshot() as catalog:
        load_listings(catalog.client, catalog)
        assert len(catalog.listings) == 663
        assert sum(row.card['cookable'] for row in catalog.listings.values()) == 3
        batches = []
        for seed in range(5):
            ids, score = random_diverse_ids(catalog.listings, catalog.discovery_vectors, seed=seed)
            assert len(set(ids)) == 4 and score < .8
            for a, b in combinations(ids, 2):
                x, y = np.array(catalog.discovery_vectors[a]), np.array(catalog.discovery_vectors[b])
                assert np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y)) < .8
            batches.append(tuple(ids))
        assert len(set(batches)) > 1
        with open_session_graph(catalog, tmp_path / 'sessions.sqlite') as graph:
            app.state.sessions = Sessions(graph, catalog, tmp_path / 'sessions.sqlite')
            app.state.secret = 'test-only'
            client = TestClient(app, headers={'Authorization': 'Bearer test-only', 'X-CookMate-Owner': 'test/a'})
            try:
                view = client.post('/api/cookmate/sessions').json()
                assert len(view['recommendations']) == 4
                uri = '/api/cookmate/sessions/' + view['session_id']
                response = client.post(uri + '/events', headers={
                    'Idempotency-Key': 'browse', 'X-Expected-Revision': str(view['revision'])},
                    json={'event': 'browse_recipes', 'payload': {}})
                assert response.status_code == 200
                assert len(response.json()['recommendations']) == 663
                assert len(client.get('/api/cookmate/library').json()['recipes']) == 663
                detail = client.get('/api/cookmate/recipes', params={'recipe_id': 'unitools:spaghetti-carbonara'})
                assert detail.status_code == 200
                assert detail.json()['recipe_name'] == 'Spaghetti carbonara'
                assert len(detail.json()['instructions']) == 6
                assert '200 g Spaghetti' in ' '.join(detail.json()['ingredients'])
                assert not detail.json()['cookable']
                assert client.get('/api/cookmate/recipes', params={'recipe_id': 'missing'}).status_code == 404
                assert client.get('/api/cookmate/recipes', params={'recipe_id': 7980}).json()['text']
                assert client.get('/api/cookmate/recipes', params={'recipe_id': 7980},
                                  headers={'Authorization': 'Bearer wrong'}).status_code == 401
                from src.schemas.search import RecipeSearchCriteria
                search_id = 'unitools:spaghetti-carbonara'
                with patch('src.workflows.discovery.parse_search', return_value=RecipeSearchCriteria(semantic_query='carbonara')), \
                     patch('src.retrieval.embeddings.embed_query', return_value=catalog.discovery_vectors[search_id]):
                    response = client.post(uri + '/events', headers={
                        'Idempotency-Key': 'search', 'X-Expected-Revision': str(response.json()['revision'])},
                        json={'event': 'search_recipes', 'payload': {'query': 'carbonara'}})
                assert response.status_code == 200
                assert response.json()['recommendations'][0]['recipe_id'] == search_id
                assert not response.json()['recommendations'][0]['cookable']
                assert len(catalog.recipes) == 3
            finally:
                client.close()


def test_diverse_sampling_fills_group_when_catalog_is_similar():
    vectors = {i: np.ones(5) for i in range(6)}
    ids, score = random_diverse_ids(vectors, vectors, seed=10)
    assert len(set(ids)) == 4
    assert score > .99
    assert random_diverse_ids([], {}) == ([], None)
