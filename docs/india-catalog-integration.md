# Indian catalog integration

Verified locally on 2026-12-27. The existing FastAPI, LangGraph, Pydantic,
SQLite, Qdrant and Figma Make architecture is retained.

## Results

| Stage | Count |
| --- | ---: |
| Manifest records / unique IDs / unique URLs | 200 / 200 / 200 |
| Swasthi / Dassana | 100 / 100 |
| Full source cards extracted | 200 |
| Structured recipes validated | 200 |
| Dedicated Qdrant records indexed | 200 |
| Recipes available and cookable through the frontend API | 200 |
| Selection → servings → checklist → guided session starts | 200 |
| Failed source extraction, validation or indexing | 0 |

A two-source sample was exercised before the bulk import. Bulk conversion is
deterministic and source-backed; embeddings use local Ollama
`qwen3-embedding:0.6b`. No paid generation API was used for ingestion or tests.
The supplied ONNX embeddings were not reused because compatibility with the
application's Ollama encoder was unverified.

All 30 supplied search cases were rerun with fresh local application embeddings,
hybrid ranking and the existing diversity reranker: 28/30 expected dishes ranked
first, 30/30 ranked within the first three. The two second-place cases were
"basmati flavoured with cumin" and "milk balls soaked in sugar syrup".
The existing culinary knowledge index returned "Tempering / Overview" and
"Tempering / Indian Usage" for a mustard-seed tempering question.
See [machine-readable results](india-catalog-verification.json).

The full regression suite passed 211 tests and 67 subtests. TypeScript passed.
The browser journey passed with two real source recipes and mocked inference:
Browse, search, selection, servings, checklist, cooking, chat,
timer, pause/reload, mobile layout, completion and rating. Customization approval,
undo/redo and catalog migration are also covered by API tests. The serving test
verifies ingredient-linked instruction amounts scale along with ingredients.
Live model-generated advice quality is not established by mocked tests.
A separate browser check against the running real collection also passed all
200 Browse cards and pagination, strict manifest ID checks, servings, checklist,
cooking startup, persistent chat, pause/reload and mobile layout.

## Architecture and files

- `src/ingestion/india.py`: validates the supplied manifest and source mappings;
  reuses its scraper, existing validation, amount parsing and Qdrant upserts;
  normalizes full source cards and writes resumable per-recipe reports.
- `src/retrieval/india.py`, `catalog.py`, `listings.py`, `qdrant.py`: load only
  current, ready Indian records and their existing UUIDs, English search hints,
  source images and compatible vectors. Historical loading is explicit.
- `src/config/settings.py`: central active catalog, collection and cache paths.
  Old collection settings remain solely for historical tools and tests.
- `src/workflows/discovery.py`, `__init__.py`, `src/ingestion/guided.py`:
  current-catalog discovery, alternatives, strict selection and prepared cooking.
- `src/api/service.py`, `projection.py`, `main.py`: preserve endpoint/event
  contracts, filter old recommendations/history and reject old-catalog sessions.
  The health endpoint reports 200 catalog recipes and 200 ready cooking recipes;
  on-demand preparation is disabled for this prepared exclusive catalog.
- `src/tools/edits.py`: scale explicit ingredient-linked instruction measures
  while retaining source times, heat and equipment capacities.
- `code/src/app/(frontend)/page.tsx`, `cookmate.tsx`,
  `code/src/hooks/useCookMateSession.ts`, `code/src/lib/api/{types,client}.ts`:
  backend-only catalog cards/details, source images with fallback, current-catalog
  session restoration and collapsible source notes; Figma layout retained.
- `tests/test_india.py`, `tests/web_india{.cjs,_server.py}`,
  `tests/run_web_smoke.py`, `tests/catalog.py`: source-backed sample tests and
  explicit historical regression fixtures.
- `requirements.txt`, `.gitignore`, `.env.example`, `README.md`: dependencies,
  private cache exclusions and local run instructions.

No original supplied scraper or dataset was replaced. No historical collection
was deleted: Wikibooks retains 162 points, the previous combined recipe catalog
663, and culinary knowledge 464. The new collection has 200 points.

## Caching and source fidelity

Raw source cards live in ignored `cookmate_india/private/cards/`; structured
recipes and the complete success/failure report live in ignored
`data/india_catalog/`. Failed records are marked unready and excluded; retrying
the same command resumes them. Cached source cards are checked against manifest
revisions. Derived cache converter versions and indexed model tags are checked.
A repeat all-200 import completed with source fetching and embedding functions
replaced by assertions: neither was called. Startup also performs no ingestion.

Source instruction paragraphs are retained rather than regenerated from
keywords. Headings are removed from actions; where alternatives are labeled, the
first method is guided and other sections remain in notes. Dependencies follow
source order conservatively. Source ingredient lines remain available in notes.
Quantities, units, conditions and times are parsed only when explicit. Ambiguous
compound measures remain source text; missing facts are null. Unknown serving
counts require explicit user baseline confirmation before scaling. The existing
Pydantic and recipe validators reject broken structures and references.

## Commands

From the repository root, with the existing Python environment and Ollama running:

```sh
.venv/bin/python -m pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b
.venv/bin/python -m src.ingestion.india --audit
.venv/bin/python -m src.ingestion.india --limit 2
.venv/bin/python -m pytest tests/test_india.py -q
.venv/bin/python -m src.ingestion.india
.venv/bin/python -m pytest -q
COOKMATE_INDIA_SMOKE=1 .venv/bin/python tests/run_web_smoke.py
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Use one process for the local Qdrant store; stop notebooks/FastAPI before importing.
Configure the same nonempty `COOKMATE_PROXY_SECRET` in root `.env` and
`code/.env.local`; Next.js also needs `COOKMATE_API_URL=http://127.0.0.1:8000`.
In a second terminal, using Node/pnpm from `code/.mise.toml`:

```sh
cd code
pnpm install --frozen-lockfile
pnpm dev
```

Open the URL printed by Next.js (normally http://localhost:3000). Browser tests
need Playwright and installed Chromium, or `PLAYWRIGHT_MODULE`, `NODE_BIN` and
`CHROME_PATH` pointing to existing installations. Run type checks from `code/`
with `pnpm exec tsc --noEmit --incremental false`.

## Remaining limitations

- Source parsing is conservative English text processing, not a culinary review.
  Unlabeled alternatives and unusually complex measures may need manual review;
  per-action ingredient references and parallel cooking are not inferred.
- Source yields can describe pieces or volume instead of portions. No serving
  estimate is fabricated. Resizing requires a confirmed numerical baseline.
- Diet/time/exclusion filters require explicit evidence. Missing difficulty and
  verified absence metadata can produce no matches rather than guessed claims.
- Remote source images may fail or disappear; the existing fallback remains.
- Old sessions are retained in SQLite but intentionally unavailable through the
  active catalog UI. Current-catalog sessions resume normally.
- Figma production delivery remains unverified in this local environment because
  the Figma CLI is unavailable and the publishing setup lacks `FIGMA_EID`; local/browser/type verification
  does not establish a production deployment. Existing account/cloud setup is
  unchanged.
