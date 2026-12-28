from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
from fastapi.testclient import TestClient
from src.api.main import app
from src.api.service import Sessions
from src.retrieval.catalog import RecipeCatalog
from src.workflows import open_session_graph
from tests.fixtures import _version_example


@contextmanager
def api(path):
    recipe, _ = _version_example()
    catalog = RecipeCatalog(recipes={42: recipe}, vectors={42: np.array([1.0, 0.0])})
    with open_session_graph(catalog, path) as graph:
        app.state.sessions = Sessions(graph, catalog, path)
        app.state.secret = "test-only"
        client = TestClient(app, headers={"Authorization": "Bearer test-only", "X-CookMate-Owner": "guest/a"})
        yield client
        client.close()


def test_persistent_http_session(tmp_path):
    path = tmp_path / "graph.sqlite"
    with api(path) as client:
        created = client.post("/api/cookmate/sessions")
        assert created.status_code == 201, created.text
        view = created.json()
        uri = "/api/cookmate/sessions/" + view["session_id"]
        assert view["recommendations"][0]["recipe_id"] == 42
        assert client.get(uri, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get(uri, headers={"X-CookMate-Owner": "other"}).status_code == 404
        assert client.get(uri + "0").status_code == 404

        def send(name, **payload):
            nonlocal view
            hdr = {"Idempotency-Key": str(view["revision"]), "X-Expected-Revision": str(view["revision"])}
            body = {"event": name, "payload": payload}
            res = client.post(uri + "/events", headers=hdr, json=body)
            assert res.status_code == 200, res.text
            view = res.json()
            assert view["response"]["type"] != "error", view["response"]
            return hdr, body

        send("select_recipe", recipe_id=42)
        send("accept_recipe")
        send("set_servings", servings=4)
        ref = {"version": view["version"], "recipe_id": 42}
        send("confirm_checklist", **ref)
        send("start_cooking", **ref)
        step = view["cooking"]["current_step"]
        rev = str(view["revision"])
        hdr = {"Idempotency-Key": "timer", "X-Expected-Revision": rev}
        body = {"event": "start_timer", "payload": {"step_id": step, "seconds": 60}}
        with ThreadPoolExecutor(2) as pool:
            responses = list(pool.map(lambda _: client.post(uri + "/events", headers=hdr, json=body), range(2)))
        assert [r.status_code for r in responses] == [200, 200]
        view = responses[0].json()
        assert view["revision"] == int(rev) + 1
        assert client.post(uri + "/events", headers={**hdr, "Idempotency-Key": "other"}, json=body).status_code == 409
        send("pause_cooking")
        with patch("src.agents.review.AgentTools._chat",
                   return_value='{"intent":"technique","answer":"Follow the current instruction."}'):
            send("user_message", message="How should I do this step?")
        assert view["response"]["type"] == "text"
        assert view["cooking"]["current_step"] == step
        assert view["conversation"][-1]["content"] == "Follow the current instruction."
    with api(path) as client:
        restored = client.get(uri).json()
        assert restored == view
        assert len(restored["cooking"]["timers"]) == 1
        assert client.post(uri + "/events", headers=hdr, json=body).json()["revision"] == int(rev) + 1
        assert client.get(uri).json()["revision"] == view["revision"]

        source = {"session_id": restored["session_id"], "revision": restored["revision"]}
        fork = client.post("/api/cookmate/sessions", headers={"Idempotency-Key": "saved"}, json=source)
        assert fork.status_code == 201, fork.text
        assert fork.json()["recipe"] == restored["recipe"]
        assert fork.json()["phase"] == "recipe_review"
        assert fork.json()["cooking"] is None
        assert client.get(uri + '?revision=' + str(restored['revision'])).json() == restored
        assert client.get(uri + '?revision=' + str(restored['revision']),
                          headers={"X-CookMate-Owner": "other"}).status_code == 404
        assert client.post("/api/cookmate/sessions", json=source,
                           headers={"X-CookMate-Owner": "other"}).status_code == 404


def test_http_journey_and_failure_isolation(tmp_path, caplog):
    import logging
    import json
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    with api(tmp_path / "journey.sqlite") as client:
        view = client.post('/api/cookmate/sessions').json()
        uri = '/api/cookmate/sessions/' + view['session_id']
        def send(name, **payload):
            nonlocal view
            headers = {'Idempotency-Key': str(view['revision']), 'X-Expected-Revision': str(view['revision'])}
            body = {'event': name, 'payload': payload}
            response = client.post(uri + '/events', headers=headers, json=body)
            assert response.status_code == 200, response.text
            view = response.json()
            assert view['response']['type'] != 'error', view['response']
            return headers, body
        send('browse_recipes')
        send('select_recipe', recipe_id=42)
        original = view['recipe']
        send('missing_ingredients')
        send('submit_ingredients', ingredient_ids=[3])
        proposal = view['pending_proposal']['proposal_id']
        assert view['recipe'] == original
        send('reject_proposal', proposal_id=proposal)
        assert view['recipe'] == original
        send('missing_ingredients')
        send('submit_ingredients', ingredient_ids=[3])
        proposal = view['pending_proposal']['proposal_id']
        headers, body = send('accept_proposal', proposal_id=proposal)
        assert len(view['recipe']['ingredients']) == 2
        assert client.post(uri + '/events', headers=headers, json=body).json() == view
        send('accept_recipe')
        send('set_servings', servings=4)
        ref = {'recipe_id': 42, 'version': view['version']}
        stale = client.post(uri + '/events', headers={'Idempotency-Key': 'stale', 'X-Expected-Revision': str(view['revision'])},
                            json={'event': 'confirm_checklist', 'payload': {**ref, 'version': 999}})
        assert stale.status_code == 409
        send('confirm_checklist', **ref)
        send('start_cooking', **ref)
        before = view
        with patch('src.agents.review.AgentTools._chat', side_effect=ConnectionError('private-provider-detail')):
            response = client.post(uri + '/events', headers={'Idempotency-Key': 'failed-model', 'X-Expected-Revision': str(view['revision'])},
                                   json={'event': 'user_message', 'payload': {'message': 'private-user-message'}})
        assert response.json()['response']['type'] == 'text'
        view = response.json()
        assert view['recipe'] == before['recipe'] and view['cooking'] == before['cooking']
        assert 'complete_step' in view['response']['available_actions']
        while view['phase'] == 'cooking':
            active = view['cooking']['active_steps']
            available = view['cooking']['available_steps']
            if active:
                send('complete_step', step_id=active[0])
            elif available:
                send('start_step', step_id=available[0])
            else:
                send('finish_cooking')
        send('submit_feedback', rating=5, comment='Nice result')
        library = client.get('/api/cookmate/library').json()
        assert library['history'][0]['rating'] == 5
        assert library['history'][0]['session'] == view['session_id']
        assert client.get('/api/cookmate/library', headers={'X-CookMate-Owner': 'other'}).json()['history'] == []
        assert client.post(uri + '/events', headers={'Idempotency-Key': 'bad', 'X-Expected-Revision': str(view['revision'])},
                           json={'event': 'submit_feedback', 'payload': {'rating': 9}}).status_code == 422
        assert client.post('/api/cookmate/sessions').json()['session_id'] != view['session_id']
        logs = [json.loads(record.message) for record in caplog.records if record.message.startswith('{')]
        assert any(row.get('event') == 'accept_proposal' and row.get('resulting_phase') == 'recipe_review' for row in logs)
        assert all('request_id' in row for row in logs)
        assert 'private-user-message' not in caplog.text and 'private-provider-detail' not in caplog.text
