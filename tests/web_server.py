"""Offline browser fixture. Run only with python -m tests.web_server."""
if __name__ == '__main__':
    import json
    import os
    from contextlib import asynccontextmanager
    from pathlib import Path
    from types import SimpleNamespace
    from unittest.mock import patch
    import numpy as np
    import uvicorn
    from src.api.main import app
    from src.api.service import Sessions
    from src.retrieval.catalog import RecipeCatalog
    from src.schemas.search import RecipeSearchCriteria
    from src.workflows import open_session_graph
    from tests.fixtures import _version_example

    @asynccontextmanager
    async def lifespan(app):
        recipe, _ = _version_example()
        # Exercise baseline confirmation rather than assuming a source yield.
        recipe.recipe.servings = None
        catalog = RecipeCatalog(recipes={42: recipe}, vectors={42: np.array([1., 0.])}, client=object())
        path = Path(os.environ['COOKMATE_TEST_DB'])
        with open_session_graph(catalog, path) as graph, \
             patch('src.llm.client.PROVIDERS', {'openai': blocked, 'ollama': blocked}), \
             patch('src.workflows.discovery.parse_search', return_value=RecipeSearchCriteria(semantic_query='greens')), \
             patch('src.workflows.discovery.search_recipes', return_value=[SimpleNamespace(id=42, score=1.)]), \
             patch('src.agents.review.AgentTools._chat', return_value=json.dumps({'intent': 'technique', 'answer': 'Follow the current instruction.'})):
            app.state.sessions = Sessions(graph, catalog, path)
            app.state.secret = os.environ['COOKMATE_PROXY_SECRET']
            yield

    def blocked(*args, **kwargs):
        raise AssertionError('Live model calls are forbidden in browser tests.')

    app.router.lifespan_context = lifespan
    uvicorn.run(app, host='127.0.0.1', port=8088)
