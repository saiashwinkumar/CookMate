"""Offline browser fixture using source-validated Indian recipes and mocked chat."""
if __name__ == '__main__':
    import json,os
    from contextlib import asynccontextmanager
    from pathlib import Path
    from unittest.mock import patch
    import numpy as np
    import uvicorn
    from qdrant_client import QdrantClient
    from src.api.main import app
    from src.api.service import Sessions
    from src.config import settings
    from src.ingestion.india import read_manifest,normalize,document
    from src.retrieval.catalog import load_catalog
    from src.retrieval.qdrant import index_docs
    from src.schemas.search import RecipeSearchCriteria
    from src.workflows import open_session_graph
    from cookmate_india.import_local import CACHE

    def blocked(*args,**kwargs):raise AssertionError('Live model calls are blocked in browser tests.')

    def chat(self, instructions, data, schema=None):
        import time
        message = data.get('message', '')
        if 'slow unanswered' in message:
            time.sleep(1)
            raise ValueError('Unsupported test response')
        if 'unavailable answer' in message:
            raise ValueError('Unsupported test response')
        if data.get('suggestion_focus') == 'mise_en_place':
            return json.dumps({'answer':'Set out what the current action needs before you turn on the heat.', 'source_numbers':[]})
        if (schema or {}).get('title') == 'CookingAnswer':
            return json.dumps({'answer':'Follow the current source instruction.', 'source_numbers':[]})
        return json.dumps({'intent':'technique','answer':'Follow the current source instruction.'})

    @asynccontextmanager
    async def lifespan(app):
        rows=read_manifest();selected=[rows[0],rows[100]]
        client=QdrantClient(':memory:')
        docs=[]
        for row in selected:
            raw=json.loads((CACHE/'cards'/(row['id']+'.json')).read_text())
            docs.append(document(row,normalize(row,raw),raw))
        vectors=np.eye(2,1024).tolist()
        with patch('src.retrieval.qdrant.embed',return_value=vectors):
            index_docs(client,settings.INDIA_RECIPE_COLLECTION,docs)
        catalog=load_catalog(client)
        path=Path(os.environ['COOKMATE_TEST_DB'])
        with open_session_graph(catalog,path) as graph, \
             patch('src.llm.client.PROVIDERS',{'openai':blocked,'ollama':blocked}), \
             patch('src.workflows.discovery.parse_search',return_value=RecipeSearchCriteria(semantic_query='creamy tomato butter gravy paneer')), \
             patch('src.retrieval.embeddings.embed_query',return_value=vectors[0]), \
             patch('src.agents.review.AgentTools._chat',new=chat):
            app.state.sessions=Sessions(graph,catalog,path);app.state.secret=os.environ['COOKMATE_PROXY_SECRET']
            yield
        client.close()
    app.router.lifespan_context=lifespan
    uvicorn.run(app,host='127.0.0.1',port=8088)
