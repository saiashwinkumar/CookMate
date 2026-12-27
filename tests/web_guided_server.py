"""Offline dynamic recipe browser fixture; all live model providers are blocked."""
if __name__ == '__main__':
    import json
    import os
    from contextlib import asynccontextmanager
    from pathlib import Path
    from unittest.mock import patch
    import uvicorn
    from src.api.main import app
    from src.api.service import Sessions
    from src.retrieval.listings import load_listings
    from src.workflows import open_session_graph
    from tests.catalog import catalog_snapshot
    from tests.fixtures import _sample_chilli_rice

    def blocked(*args, **kwargs):
        raise AssertionError('Live provider calls are forbidden in browser tests.')

    def extracted(document, **kwargs):
        recipe = _sample_chilli_rice()
        recipe.recipe.name = document['recipe_name']
        recipe.metadata.source = document['source']
        recipe.metadata.revision_id = document.get('revision_id')
        return recipe

    @asynccontextmanager
    async def lifespan(app):
        path = Path(os.environ['COOKMATE_TEST_DB'])
        with catalog_snapshot() as catalog:
            load_listings(catalog.client, catalog)
            catalog.guided_cache = path.parent / 'recipes'
            with open_session_graph(catalog, path) as graph, \
                 patch('src.llm.client.PROVIDERS', {'openai': blocked, 'ollama': blocked}), \
                 patch('src.ingestion.guided.extract_recipe', side_effect=extracted), \
                 patch('src.agents.review.AgentTools._chat', return_value=json.dumps({'intent': 'technique', 'answer': 'Follow the current instruction.'})):
                app.state.sessions = Sessions(graph, catalog, path)
                app.state.secret = os.environ['COOKMATE_PROXY_SECRET']
                yield

    app.router.lifespan_context = lifespan
    uvicorn.run(app, host='127.0.0.1', port=8088)
