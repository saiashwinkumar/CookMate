# Publisher recipe extras

`src/schemas/recipe_extras.py` defines `RecipeExtras`. Its seven list fields all
default to empty lists: `complementary_dishes`, `alternative_dishes`,
`step_images`, `faqs`, `pro_tips`, `serving_suggestions`, and `storage_tips`.
Every item retains publisher-page references with block IDs, heading context
and verbatim source quotes. The root records the recipe UUID, card revision,
full HTML hash, structured-recipe fingerprint, timestamps, extraction version,
publisher/author and local classifier status.

## Ingestion and storage

1. `cookmate_india/import_local.py` shares its approved-host, robots-aware,
   rate-limited fetcher between recipe cards and full HTML. HTML snapshots are
   stored privately by content hash. The same `validate_card` check compares
   the page's embedded recipe card against the supplied manifest.
2. `src/ingestion/extras.py` parses the article body with BeautifulSoup and
   heading scopes, excluding navigation, comments, recipe-card duplicates,
   related-post grids, scripts and social widgets. It extracts DOM/JSON-LD FAQs,
   linked serving recommendations, explicitly suggested alternative dishes,
   individual advice passages and lazy-loaded publisher step photographs.
   Repeated FAQ questions from structured data and article markup are deduplicated,
   retaining the fullest source answer and its own citations.
3. The existing local ingestion model returns `ExtrasSelection`, containing
   only source block/link IDs and tip categories. It cannot supply new prose,
   recipe names, photograph URLs, quantities or invented FAQ answers. Unknown
   IDs, unsupported relationships and cross-question FAQ answers are rejected.
   Valid model selections are hydrated from the parsed HTML and revalidated.
4. `src/ingestion/india.py --extras` attaches the validated `recipe_extras`
   payload to the existing recipe UUID. Cooking instructions and UUID mappings
   keep their existing structured schema. Extras failure does not mark a valid
   cooking recipe unready.
5. `src/retrieval/india.py` validates the optional metadata on loading and adds
   `extras` to the existing `GET /api/cookmate/recipes?recipe_id=...` response.
   Recipe discovery remains restricted to the existing active catalog.

Linked dishes outside the 200-record manifest retain their source URLs and have
no `catalog_recipe_id`; they are references, not additional discovery cards.
No related recipe pages or photo binaries are automatically downloaded. Photo
records use actual publisher image URLs, captions, alt text and neighboring
instruction prose. An image gets a cooking step ID only from a conservative
text match; page photo numbering is never assumed to equal recipe-card numbering.
Unmatched photographs retain their article context for review.

Pro tips use `ingredients`, `preparation`, `technique`, `doneness`, `equipment`,
`troubleshooting`, `safety` or `general` categories. Storage extraction requires
actual storage/reheating guidance; mentions of store-bought or frozen ingredients
alone do not qualify. Missing information stays empty.

## Incremental operation

- HTML: `cookmate_india/private/pages/<uuid>/<html-hash>.html`, with matching
  metadata and an atomic `latest.json` pointer. Card and HTML hashes remain
  independent, so article changes can be detected without changing recipe IDs.
- Extras: `data/india_catalog/extras/`, with recipe/page/model/prompt-sensitive
  result caches and per-batch selection caches. Structured-recipe changes
  invalidate image associations; classification caches depend on actual parsed
  input so irrelevant HTML changes can reuse prior selections.
- Outcomes: `data/india_catalog/report.json` records per-recipe extras counts,
  `complete`, `partial`, `not_requested` or `failed` status, and safe warnings.
  Failed classifier batches are not cached as successful; valid batches survive
  interruptions and are reused on retry. Partial results retain validated
  parser facts and accepted selections.
- Ordinary recipe imports preserve same-revision extras. Qdrant payload-only
  updates do not re-embed unchanged titles/text. A changed source revision never
  inherits old extras silently. Startup performs neither fetching nor generation.

The existing ingestion provider/model settings apply; extras classification
requires the local Ollama provider and has no paid-provider fallback. HTML and
tip vectors containing publisher material are ignored by Git. Source revision
drift is reported for review rather than rewriting the curated manifest.

## Commands

With Ollama available, stop the single FastAPI process holding local Qdrant,
then run from the repository root:

```sh
.venv/bin/python -m src.ingestion.india --limit 2 --extras
.venv/bin/python -m src.ingestion.india --extras
.venv/bin/python -m src.ingestion.india --limit 2 --extras-parser-only
.venv/bin/python -m src.ingestion.india --limit 2 --refresh-extras
.venv/bin/python -m src.ingestion.india --limit 2 --extras --index-extra-tips
.venv/bin/python -m pytest tests/test_recipe_extras.py -q
.venv/bin/python -m pytest -q
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

The two-record limit alternates publishers. An unchanged repeat reuses source
HTML, structured recipes and successful classifier batches. To process all 200,
omit the limit; full article enrichment is intentionally opt-in.

## Optional semantic passages

`--index-extra-tips` uses the existing local embedding model in
`cookmate_india_recipe_tips_v1`. It indexes source tips, serving/storage passages
and FAQs with recipe UUID, source revision, page hash, category and attribution.
Stable content-derived IDs deduplicate updates. Superseded passage deletion is
scoped to this recipe's extras; existing recipe and culinary collections remain
intact. Recipe vectors do not change.

`src.retrieval.india.search_recipe_extras(client, recipe_id, question,
extra_types=('storage_tips',))` scopes queries to the current ready recipe,
revision and extras snapshot. An empty result is valid when the source contains
no matching guidance. The existing culinary knowledge base remains available
for general cooking assistance.

## Verification

All 200 publisher pages have now been enriched with the local model: 120 complete
passes and 80 partial passes. Partial passes retain validated parser facts and
accepted model selections; unsupported selections remain rejected and retryable.
All 200 recipes remain cookable. See [sample and full-catalog results](recipe-extras-verification.json)
for counts and classifier warnings. Recipe-vector equality was checked across all 200 records.
Cache verification blocked network fetching, generation and embedding calls
while repeating ordinary imports and unchanged passage indexing.

Tests cover empty fields, provenance, explicit dish links, FAQ pairing, lazy
images, uncertain image associations, rejected model references, cache recovery,
source drift, metadata-only updates, recipe-scoped passage retrieval and stale
passage cleanup. Current step-context caches cover all 200 recipes, with 898
photo assignments and 810 tip assignments across validated methods. Ambiguous
photographs and advice are intentionally omitted from cooking steps.

Local verification passed 228 Python tests and 67 subtests. The initial sample includes
one complete local-model pass and one partial pass with unsupported selections
rejected for retry; parser-backed information remains available in both records.
