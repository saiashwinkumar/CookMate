# CookMate • 200 Indian recipes

This snapshot is for search experiments. Open manifest.csv to inspect each title, English search hint, publisher, source URL, yield, elapsed time and rating. Recipe cards came from [Swasthi’s Recipes](https://www.indianhealthyrecipes.com/) and [Dassana’s Veg Recipes](https://www.vegrecipesofindia.com/). Swasthi’s selection includes eggs and chicken.

## 1. Run the packaged index

Use Python 3.11 or 3.12. Run commands from the folder containing cookmate_india, ideally the CookMate project root. An isolated environment keeps the standalone check separate from application dependencies.

```sh
python3 -m venv .venv-india
source .venv-india/bin/activate
python -m pip install -r cookmate_india/requirements.txt
python -m cookmate_india.catalog test
```

This verifies counts, IDs, vector alignment and readback, then runs 30 pre-embedded queries offline. Each row shows the target rank under cosine search, the rank after reranking and the top result. No API key, Ollama service or model download is needed for this test.

The Qdrant local database lives in db/. Its collection is cookmate_india_qwen3_onnx_v1. To rebuild in a separate empty directory, run `python -m cookmate_india.catalog rebuild --db ./india_rebuilt`. This uses recipes.jsonl and index.npz. The archive contains IDs and normalized float32 vectors in matching row order. Qdrant local storage supports one process at a time.

## 2. Import into the existing CookMate project

Switch back to your project environment. Close notebooks and stop the FastAPI process if either holds the project's local Qdrant lock. Use the configured Ollama embedding model. With CookMate's default model, run the following from your repository root with Ollama running.

```sh
deactivate
# Activate your existing CookMate environment now.
ollama pull qwen3-embedding:0.6b
python -m cookmate_india.import_local --limit 2
python -m cookmate_india.import_local
```

These commands use CookMate's open_client and index_docs to embed the catalog in the project's local store. The collection cookmate_india_ollama_v1 is separate from the Wikibooks collection. Repeating an unchanged import skips stored payloads. The default imports dish facts, measurements, search hints and technique mentions. No source pages are fetched by default. The application does not switch collections automatically. Test retrieval in a notebook using the following cell.

```python
from src.retrieval.qdrant import open_client
from src.retrieval.embeddings import embed_query
from cookmate_india.catalog import PROMPT, rank
from cookmate_india.import_local import NAME
import numpy as np

q = "a South Indian chickpea curry with coconut"
client = open_client()
try:
    v = np.asarray(embed_query(PROMPT + q))
    _, hits = rank(client, q, v, collection=NAME)
    for h in hits[:4]:
        print(h.payload["title"], h.payload["url"])
finally:
    client.close()
```

Ollama re-embeds the documents with the local runtime and enhanced search text. The packaged ONNX scores apply only to the standalone version. Keep model versions separate, even if dimensions match. The import and check do not change your frontend or LangGraph wiring.

## 3. Optional ordered steps and guided cooking

The download omits original instruction prose, photos and article text. Keep any source material private and confirm permission for your intended use before fetching or publishing it. The data package does not grant rights to republish the publishers' content. Keep both the private cache and the project's Qdrant storage out of public repositories.

If authorized, install the scraper in your existing CookMate environment. Start with one recipe from each publisher.

```sh
python -m pip install 'recipe-scrapers==15.14.0' requests
python -m cookmate_india.import_local --full --limit 2
```

The full mode uses requests and scrape_html, respects robots rules, waits between requests, caches matching cards and reports source drift. It writes cookmate_india_ollama_v1_steps. Remove the limit to fetch all 200. Review any skipped URLs in private/failures.json. Source changes can prevent a match. Cached cards are reused on later runs.

For an optional structured extraction trial, check the configured ingestion model and cost before running. This calls CookMate’s extract_recipe, which may use your configured model provider. Use a local provider if source content must stay on your machine.

```sh
python -m cookmate_india.import_local --guided --limit 2
```

Inspect private/structured/ before expanding the batch. Check the ingredient units, alternate methods, dependencies, yield and quantities. For a separate Indian-only notebook session, replace the usual load_catalog call with the following. Restart the kernel before returning to the usual catalog.

```python
from src.config import settings
from src.retrieval.qdrant import open_client
from cookmate_india.import_local import FULL, load_indian_catalog
client = open_client()
catalog = load_indian_catalog(client)
settings.RECIPE_COLLECTION = FULL
settings.RAG_RECIPE_COLLECTION = FULL
print(len(catalog.recipes))
# Pass catalog to your graph. Call client.close() when the session ends.
```

Avoid mixing a partially extracted catalog with a larger search collection unless searches are filtered to the loaded recipe IDs. The loader supplies source total time only. Dietary and allergy exclusions require separate verification. The app's default discovery and adaptation searches do not automatically use the standalone reranker.

## Data and evaluation

| Category | Swasthi | Dassana |
|---|---:|---:|
| Curries and vegetable sides | 25 | 25 |
| Breakfast and tiffin | 20 | 20 |
| Rice dishes | 15 | 15 |
| Dal, sambar and rasam | 15 | 15 |
| Snacks | 10 | 10 |
| Chutneys and accompaniments | 10 | 10 |
| Desserts | 5 | 5 |

The selection has 200 distinct titles, canonical URLs, UUIDs and ingredient-plus-step hashes. It includes regional and method variants such as plain and masala dosa. Related dishes can share ingredients. Each card had at least five ingredient entries, five step entries, a reported yield and positive total time. Source ratings are at least 4.25 out of 5, sometimes with very few votes. The recipes have not been kitchen-tested. The 3,334 ingredient entries can include alternatives and repeated ingredients. The 4,116 step entries can include alternative cooking methods. Publisher yields may be pieces or batches. Check the page before scaling.

The English search_hint is a short manually written retrieval aid. The step_index contains keyword and time mentions extracted per step. Both are approximate. Never treat them as executable cooking instructions, allergy guarantees or a schedule. The title and ingredient reranker is for positive queries. Handle requests such as “without peanuts” with explicit ingredient exclusion checks.

Every ONNX embedding represents the text field of one recipe, including title, category, cuisine, simplified ingredient names and technique mentions. English hints are used at reranking time. Recipe IDs are UUIDv5 of canonical URLs. The revision hash covers the raw ingredient list and whitespace-cleaned steps. See transform.py.

The first 20 prompts informed tuning. On the final 10 fresh prompts, the target was first 6 times with cosine alone and 9 times with reranking, and within the first three 10 times after reranking. The ambiguous milk-ball query returned rasgulla first and gulab jamun second. This small hand-written test has one expected dish per query, so it is a smoke test. See tests.json and results.json. All 200 cards passed local transformation and Qdrant readback. The project index function was exercised with cached embeddings. Live Ollama, structured LLM generation and the application UI remain untested.

## Optional arbitrary queries with the original ONNX encoder

Use the standalone environment. Download the tokenizer and quantized model from the pinned revision. The weights are about 614 MB and are excluded from the ZIP.

```sh
python -m pip install 'onnxruntime==1.32.0' 'tokenizers==0.22.2'
mkdir -p cookmate_india/models
BASE=https://huggingface.co/onnx-community/Qwen3-Embedding-0.6B-ONNX/resolve/c25a394dd583836952667c12f008335071b3f43d
curl --fail --location "$BASE/tokenizer.json" --output cookmate_india/models/tokenizer.json
curl --fail --location "$BASE/onnx/model_quantized.onnx" --output cookmate_india/models/model_quantized.onnx
(cd cookmate_india/models && shasum -a 256 -c ../model.sha256)
python -m cookmate_india.catalog search --model-dir cookmate_india/models --query 'breakfast using vermicelli'
```

The CPU encoder processes each input separately with last-token pooling and L2 normalization. Use the same encoder for new vectors. The search instruction is defined in catalog.py.
