# CookMate

Run the modules from the project root with the existing Python environment.
The original `test.ipynb` remains a standalone record of the implementation.

## Active Indian recipe catalog

The application exclusively serves the supplied **200 recipes: 100 Swasthi's
Recipes and 100 Dassana's Veg Recipes**. `ACTIVE_RECIPE_CATALOG` and
`INDIA_RECIPE_COLLECTION` in `src/config/settings.py` select `india_200` and
`cookmate_india_catalog_v1`. Historical recipe collections are preserved for
notebooks and regression tests; the application never falls back to them.
The culinary knowledge collection remains active for techniques and assistance.

With Ollama running and `qwen3-embedding:0.6b` installed, run from the root:

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.ingestion.india --audit
.venv/bin/python -m src.ingestion.india --limit 2
.venv/bin/python -m pytest tests/test_india.py -q
.venv/bin/python -m src.ingestion.india
```

Stop FastAPI or notebooks holding the local Qdrant store before ingestion.
The two-recipe sample uses one recipe from each source. Ingestion reuses the
supplied robots-aware, rate-limited source scraper and verifies source revisions
against the manifest. It converts complete recipe-card prose to the existing
Pydantic schema; step keywords are never used as instructions. No generation
API is used for bulk processing. Supplied quantized ONNX vectors are not assumed
compatible: embeddings are generated with the application's local Ollama model.

Source cards are cached privately in `cookmate_india/private/cards/`, structured
recipes in `data/india_catalog/structured/`, and per-recipe outcomes in
`data/india_catalog/report.json`. Rerunning the same command resumes failures
and reuses unchanged cards, structured recipes and indexed vectors. Startup
only loads the validated collection, without fetching or embedding. A missing
collection produces an actionable startup error rather than showing old data.

All 200 recipes were extracted, validated, indexed and made cookable locally.
Unknown source facts remain unknown. Instructions retain source prose and
conservative sequential dependencies. Complete validated alternative methods can
be selected before cooking; incomplete alternatives remain in the source notes.
See [integration results and limitations](docs/india-catalog-integration.md).

### Publisher article extras

Opt into full-page extras with the existing ingestion command. BeautifulSoup
extracts publisher photographs, FAQs, serving links, tips and storage guidance;
the local ingestion model selects and classifies source evidence using a strict
Pydantic schema. The metadata stays alongside each recipe in Qdrant under
`recipe_extras`, and the existing recipe-detail endpoint exposes it as `extras`.

Stop FastAPI before opening the local Qdrant store for ingestion:

```sh
.venv/bin/python -m src.ingestion.india --limit 2 --extras
.venv/bin/python -m src.ingestion.india --extras
```

Use `--extras-parser-only` for HTML extraction without a model call,
`--refresh-extras` to re-fetch and revalidate the page, and `--index-extra-tips`
to create optional recipe-scoped passage vectors in a separate collection.
Article extras are not fetched or generated at startup. Metadata-only updates
reuse recipe vectors. See [extras schema, caching and commands](docs/recipe-extras.md).

Guided cooking keeps monitoring instructions, corrections, and doneness cues with
their source step. Complete source alternatives appear in the recipe overview.
Step photos and up to two publisher tips are matched offline from the recipe's
cached article extras. Expand **Cooking terms** during a step for brief definitions.
The 62-term glossary draws on entries in the existing culinary index.
See [normalization, matching rules and glossary sources](docs/cooking-assistance.md).
The overview includes source FAQs, related dishes, a compact cooking outline
and up to two cosine-similar catalog recipes. Completion highlights serving and
storage guidance and links to available complementary dishes.
See [overview behavior and verification](docs/recipe-overview.md).

Build procedure and step-assistance caches from the saved cards and extras
without taking the Qdrant lock:

```sh
.venv/bin/python -m src.ingestion.procedure
.venv/bin/python -m src.ingestion.procedure --refresh-extras
.venv/bin/python -m src.ingestion.procedure --llm --recipe-id RECIPE_UUID
```

The second command runs the local model on source paragraph references and saves
the validated result for the next backend startup. Active sessions keep their
approved snapshots. Photos and ranked tips are checked against the current
method, instructions, ingredients, and equipment before display.

Suggested cooking questions use up to two publisher FAQs with a weighted cosine
similarity of at least 0.5. The active instruction contributes 80% of the score,
with the remaining weight assigned to earlier instructions. If no FAQ qualifies,
CookMate offers contextual preparation or doneness questions.

After refreshing publisher data, cache neutral display wording with the local
ingestion model. The command resumes from accepted edits, checks quantities,
and retains source quotations for provenance and photo matching:

```sh
.venv/bin/python -m src.ingestion.editorial
```

The web API uses this cache for instructions, article advice and FAQ answers.
Subjective advice is attributed to the recipe author. Source snapshots and
executable recipes retain the publisher wording.

To generate reviewed recipe FAQs offline from cached publisher articles and
CookMate's culinary index, run the local Qwen pipeline. Limit the first run to
a recipe or two so you can inspect the results before processing the catalog.

```sh
.venv/bin/python -m src.ingestion.recipe_faq --limit 2
.venv/bin/python -m src.ingestion.recipe_faq
```

FAQ generation, answer writing and review run separately. The review uses an
80/100 minimum and rejects unsafe or unsupported answers. Each recipe keeps up
to ten questions, with cosine similarity used to avoid repeats. Files under
`data/india_catalog/generated_faqs/` include accepted answers, evidence,
per-question review decisions and vectors. Use `--recipe-id` to select a
recipe and `--min-score` to evaluate a different acceptance threshold. By
default, recipes that already have publisher FAQs are skipped; their publisher
FAQs remain available to the app as-is. Use `--include-publisher-faqs` only when
you explicitly want additional generated FAQs for those recipes. A rerun skips completed recipes
whose source and settings match, and reuses saved drafts when only the review
prompt or threshold changes. The local database
only needs to be available at startup to load the recipe and knowledge indexes.

## Model configuration

Install the project dependencies with `python -m pip install -r requirements.txt`.
Copy `.env.example` to `.env` in the project root and set `OPENAI_API_KEY` there
or in the process environment. Shell environment values take precedence. Restart
the notebook kernel after changing configuration.

Interactive generation defaults to OpenAI `gpt-5.4-mini`. A missing key,
authentication failure or exhausted quota can immediately route the call to
Ollama `qwen3.5:4b`. Timeouts, network failures, rate limits and temporary
provider errors receive bounded retries first. Set `ENABLE_LLM_FALLBACK=false`
to use the primary provider exclusively. For local-only generation set
`PRIMARY_LLM_PROVIDER=ollama` and `PRIMARY_LLM_MODEL=qwen3.5:4b`.

`INGESTION_LLM_PROVIDER` and `INGESTION_LLM_MODEL` independently select the
extractor (Ollama by default). Embeddings always use the existing local Qwen
model. `LLM_TIMEOUT` controls the per-request timeout in seconds and
`LLM_MAX_RETRIES` controls additional attempts per provider (0–5).
Configure `FALLBACK_LLM_PROVIDER` and `FALLBACK_LLM_MODEL` to change the fallback.

Enable INFO logging on `cookmate.llm` for JSON records with requested and actual
models, fallback reason, token counts and elapsed seconds. Set `LLM_PRICING`
to a JSON object keyed by model name with numeric `input` and `output` USD
rates per million tokens to populate the estimate. Elapsed time includes retries.
A missing price or token count yields a null estimate. Model inference alone is retried.

## Experiment notebooks

Open any notebook with the CookMate `.venv` kernel. Each runs independently
from a fresh kernel in either the project root or `notebooks/`. In notebooks
01–05, section 3 contains the parameters. After changing them, rerun from that
section onward. The last cell keeps the run configuration, dataset fingerprints
and metrics in `results`.

| Notebook | What to try |
| --- | --- |
| [01 · Data exploration](notebooks/01_data_exploration.ipynb) | Inspect coverage by source, published cooking times, missing fields and similar recipes. |
| [02 · Ingestion validation](notebooks/02_ingestion_validation.ipynb) | Inspect the five-article pilot, full source coverage, structured rows and index writes. |
| [03 · RAG evaluation](notebooks/03_rag_evaluation.ipynb) | Compare ranked recipes, timed search, culinary passages, filtering and latency. |
| [04 · Agent evaluation](notebooks/04_agent_evaluation.ipynb) | Inspect raw replies, intent and operation mismatches, and actual tool sequences. |
| [05 · Workflow testing](notebooks/05_workflow_testing.ipynb) | Compile the session graph, reopen a SQLite checkpoint, ask a side question and inspect the state history. |
| [06 · Product demo](notebooks/06_product_demo.ipynb) | Run the single code cell once. Type `browse` for the offline menu or use the configured providers for search and conversation. |

The demo follows one in-memory LangGraph thread from discovery through cooking.
Type `help` for navigation, `history` to review the conversation, or `debug`
to toggle event, decision and tool details. Use `reset` for a new thread and
`exit` to return the current conversation in `transcript`.

The offline benchmarks replay 19 query vectors and 16 raw planner responses
captured from local Ollama in `evaluations/recordings/`. The capture metadata
includes model digests, settings and source fingerprints. Replay measures the
current application against those recorded inputs. Use the live switches to
measure fresh model behavior or inference latency. The workflow conversation
uses separate scripted replies in `tests/scenarios.py`.

## RAG collections

The local Qdrant store uses cosine distance and `qwen3-embedding:0.6b`.
The current snapshot has four collections. Only the Indian recipe collection
and culinary knowledge collection are used by the application.

| Collection | Contents |
| --- | --- |
| `cookmate_india_catalog_v1` | Active: 200 validated source recipes, stable manifest UUIDs, full structured instructions and local Ollama embeddings. |
| `wikibooks_recipes_v1` | 162 [Indian cookbook pages](https://en.wikibooks.org/wiki/Category:Indian_recipes), including regional subcategories. Numeric page IDs support the existing graph and benchmark. |
| `cookmate_recipes_pilot_v1` | The same 162 pages plus 501 [UniTools World Recipes](https://theunitools.com/data/unitools-recipes-v1.json) from release 2.0.0. Only records with known total minutes can match a time limit. |
| `cookmate_knowledge_pilot_v1` | 386 sections from [Wikibooks cooking techniques](https://en.wikibooks.org/wiki/Category:Cooking_techniques), 67 BCcampus passages, 10 individual table rows and one adapted gravy troubleshooting passage. |

The other recipe collections are historical. The 81 technique pages include a wrapper for the standalone Microwaving article.
Its content is indexed once. The BCcampus tables describe starch ratios and
dessert component replacements. Missing quantities and limitations stay null.
The source payloads retain their credits, source links and licence information.

- Wikibooks contributors and UniTools — theunitools.com publish the source material
  under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- The BC Cook Articulation Committee, [Modern Pastry and Plated Dessert Techniques](https://opentextbc.ca/modernpastryandplateddesserts/),
  BCcampus, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  CookMate extracts sections from the XHTML export and adapts the gelatinization example.

For a refresh in notebook 02, set `FETCH_SOURCES` and `EXPAND_TECHNIQUES` to
`True`. After checking the preview, enable `INDEX_SOURCES` and rerun from
section 3 with Ollama available. This keeps saved Wikibooks recipe revisions,
fetches missing pages, and upserts changed records. It does not delete older
points. The guided cooking flow still requires a matching structured extraction.

Notebook 03 runs the recorded questions offline. Set `LIVE_EMBEDDINGS=True`
for new queries. To search directly from the project root with Ollama running,
use the same functions as the notebook.

```python
from contextlib import closing
from src.config import settings
from src.retrieval.qdrant import open_client, search

with closing(open_client()) as client:
    recipes = search(client, settings.INDIA_RECIPE_COLLECTION,
                     "Suggest a paneer curry", max_minutes=30)
    guidance = search(client, settings.CULINARY_COLLECTION, "What is tadka?")
    for hit in recipes + guidance:
        print(hit.payload["title"], round(hit.score, 4), hit.payload["source"])
```

## Persistent sessions

Use one LangGraph thread per conversation. Each event reaches `END`, including
a request for clarification or proposal approval. Send the next event with the
same thread ID. A side question keeps the pending change available for a later
decision. A proposal becomes part of the draft only on explicit acceptance.

The local environment includes `langgraph-checkpoint-sqlite==3.2.0`. In another
CookMate environment, install that package for durable sessions. The default
database is `data/cookmate_sessions.sqlite`. It contains conversation history
and recipe snapshots, so keep it private. The database opens only when requested.

```python
from contextlib import closing
from src.retrieval.catalog import load_catalog
from src.retrieval.qdrant import open_client
from src.workflows import initialise_session, invoke_event, open_session_graph

with closing(open_client()) as client, open_session_graph(load_catalog(client)) as graph:
    config = initialise_session(graph)
    thread_id = config["configurable"]["thread_id"]  # Save for subsequent requests.
    print(graph.get_state(config).values["response"])
    cards = invoke_event(graph, config, "browse_recipes")
    print(cards["data"]["recipes"])

# Resume using the saved ID, even after restarting Python.
with closing(open_client()) as client, open_session_graph(load_catalog(client)) as graph:
    config = initialise_session(graph, thread_id)
    latest = graph.get_state(config)
    assert latest.next == ()
    for snapshot in graph.get_state_history(config):
        if not snapshot.next and snapshot.values.get("response"):
            print(snapshot.created_at, snapshot.values["event"], snapshot.values["phase"])
```

`open_session_graph` compiles the graph with a SQLite saver. For an isolated
in-memory run use `build_session_graph(catalog)`. A custom saver can also be
passed as `checkpointer=`. The catalog, model clients and clock stay outside the
checkpoint. Checkpoint history is newest first. Use `graph.get_state(snapshot.config)`
to inspect an earlier checkpoint. Use the thread configuration for new messages.

Notebook 05 uses a temporary database by default. Set `KEEP_CHECKPOINTS=True`
to retain its test thread. Notebook 06 normally follows serving selection,
checklist confirmation and preparation in the same thread. When the source
omits a serving count, the demo shows the original quantities and uses the
existing conversational handoff only after explicit approval.

### Frontend contract

`invoke_event` returns the display object. Pass only this object to the frontend.
The graph stores the same object under `response`. Use `GraphResponse.model_json_schema()`
and `RESPONSE_TYPES` in `src/schemas/events.py` for the contract. Every response
contains `type`, `message`, an object in `data`, and a list of `available_actions`.

| Type | Display data |
| --- | --- |
| `recipe_cards` | `recipes` with stable IDs, including an empty list for no matches |
| `recipe_preview` | Recipe summary, `recipe_id` and `version` |
| `multi_select` | `options` labels and corresponding `ingredient_ids` in the same order. Submit the IDs. |
| `numeric_input` | Input field and any supplied bounds |
| `clarification` | Follow-up question in the message |
| `modification_proposal` | Preview, operations, notes and `proposal_id` |
| `ingredient_checklist` | Measured ingredients, equipment and current version |
| `preparation_overview` | Instructions, cooking conditions and version to start |
| `cooking_tasks` | Active, available and completed step IDs, task details, progress from 0 to 100 and relevant timer data |
| `recovery_proposal` | Proposed guidance, reasons, sources and `proposal_id` |
| `completion` | Completed steps and 100 percent progress |
| `text` | Answers, citations, notifications or safety warnings |
| `error` | Explanation and valid actions for the unchanged session |

Send side questions as `user_message`. Read `data.pending_proposal` or
`data.pending_question` from the reply to keep that decision visible. Send
`accept_proposal` or `reject_proposal` with the displayed `proposal_id`. Use
the actions in the latest response, since they change with phase and progress.

## Recipe review

For a conversation, create one agent state per session and reuse it across turns.
The saved extraction contains three Wikibooks recipes and one generated suggestion.
The initial recommendation draws from that pool. Natural language edits and questions use the interactive provider.

```python
from src.agents.review import AgentTools
from src.ingestion.extraction import load_structured_recipes
from src.schemas.review import initialise_agent_state
from src.workflows.review import agent_turn

recipes, suggestion = load_structured_recipes()
tools = AgentTools(recipes=[*recipes, suggestion])
review = initialise_agent_state()
print(agent_turn(review, "Suggest a recipe", tools=tools))
```

For LangGraph, pass the catalog to each turn and keep the returned state.
The catalog joins extracted recipes to indexed pages by revision ID. It keeps
the Qdrant client and vectors outside the serialized session.

```python
from contextlib import closing
from src.retrieval.catalog import load_catalog
from src.retrieval.qdrant import open_client
from src.schemas.state import initialise_cookmate_state
from src.workflows.customization import customize
from src.workflows.discovery import discover

with closing(open_client()) as client:
    catalog = load_catalog(client)
    state = discover(initialise_cookmate_state(), "browse_recipes", catalog=catalog)
    recipe_id = next(iter(catalog.recipes))
    state = discover(state, "select_recipe", catalog=catalog, recipe_id=recipe_id)
    state = customize(state, "missing_ingredients", catalog=catalog)
    print(state["response"])
```

The graph previews edits for explicit acceptance. Diet, exclusion and duration
filters require matching entries in `verified`.

### Culinary adaptation

Use the session graph or notebook 06 for the adaptive review. The standalone
`agent_turn` example above still demonstrates the original operation planner.
In the demo, select Bonda, report one missing ingredient, then report a second
before deciding. The new proposal replaces the earlier proposal ID. You can ask
a side question, approve with `yes`, reject with `no`, or cancel. During review,
`undo` and `redo` operate on the entire approved adaptation.

The [adaptation skill](src/skills/recipe_adaptation/SKILL.md) is read at inference
time. The interactive provider assesses roles when a change is requested and saves them with the
draft version. Cleanly removable source options can use the offline path. Other
requests use the current recipe, constraints, recent context and relevant
catalog or Qdrant evidence. A reviewed swap is one possible source of evidence.
The graph checks source IDs, quantities, references, dependencies and explicit
restrictions before offering a proposal and again before committing it.
The preview shows the affected steps. A revised total is reported only when
the timing inputs support it.

Use `debug` to see decisions and tool results. The application cannot verify
product labels, cross-contact, or every hazardous instruction from unstructured
text. Check actual ingredients and equipment before using a suggestion.

Run the opt-in behavioral evaluation with the configured provider and indexed data.

```python
from evaluations.planner import evaluate_adaptations

results = evaluate_adaptations()
print(results[["case", "response", "action", "passed", "seconds"]])
```

The cases include two synthetic recipes outside the catalog. Automated checks
cover response types, proposal isolation and execution. Read the returned
messages and decisions to assess the quality of culinary advice.

## Cooking graph

Use `cook` from `src.workflows.events` for each cooking event. Keep the returned
state. Each turn ends with a response and can be resumed from JSON. If you
approved a recipe via `agent_turn`, call `cooking_state(review)` from
`src.workflows.state` to continue that session directly.

For the graph path, start with a reviewed recipe, resolve open changes and
choose a serving count. Confirm the checklist only after the user has checked
the displayed version, and start cooking on their confirmation.

```python
from src.workflows.events import cook

state = customize(state, "back_to_review", catalog=catalog)
state = customize(state, "accept_recipe", catalog=catalog)
state = customize(state, "set_servings", servings=4, catalog=catalog)
history = state["recipe_history"]
ref = {"recipe_id": history["recipe_id"], "version": history["current"]}
state = customize(state, "confirm_checklist", catalog=catalog, **ref)
state = cook(state, "start_cooking", **ref)
print(state["response"]["message"])
```

| Event | Behaviour |
| --- | --- |
| `start_step`, `complete_step` | Pass `step_id`. Focus a ready or active task, or complete an active task. The graph finishes when all steps are complete. |
| `previous_step`, `return_to_active` | Browse earlier instructions while retaining physical progress. |
| `start_timer`, `check_timers` | Start with `step_id` and `seconds`. Check explicitly for expired timers. Expiry leaves the step active. |
| `pause_cooking`, `resume_cooking` | Freeze and restart cooking timers, including after a JSON round trip. |
| `question` | Pass `message`. Retrieve culinary passages and answer with the current recipe, progress, timers and source links. |
| `problem` | Pass `message`. Evaluate recovery options and show a proposal or ask for clarification. An active pan hazard can trigger an immediate [safety warning](https://www.usfa.fema.gov/prevention/home-fires/prevent-fires/cooking/). |
| `accept_proposal`, `reject_proposal` | Supply the displayed `proposal_id`. Recovery approval attaches guidance to the active step. Adaptation approval pins a new validated recipe version and retains cooking progress and timers. |

With model services available, `user_message` can classify a question, problem or recipe change.
Approval always requires an explicit event. When a Qdrant client is already
open, pass `client=client` on guidance turns to reuse it. Notebook 05 uses
recorded vectors and scripted replies to test these branches offline.

### Guided cooking

The dependency graph defines which steps may start. `src/tools/scheduling.py`
reads the approved snapshot and groups adjacent actions into stages. It follows
source order and delays standalone heating when the following work is not ready.
It offers one short prep task when a passive wait has a running timer, the
estimated upper duration fits with 30 seconds to spare, and no known ingredient
or equipment conflicts exist. Unknown preparation duration suppresses the offer.
These are conservative English text heuristics. They cannot verify real kitchen
conditions or correct a missing dependency in the source recipe.

During cooking, render `data.schedule.stage` and `data.schedule.primary`. Offer
`data.schedule.parallel` when present. A previous instruction has
`viewing_previous=true` and is read-only. `tasks` and `available_steps` retain
their original meaning for clients that inspect all eligible work. Refresh
timers on demand, especially before accepting an older parallel suggestion.
There is no background alarm.

Notebook 06 supports `done`, `back`, `return`, `all steps`, `timer 60`, `timers`,
`pause` and `resume`. Choose **While waiting** to begin suggested prep and
**Switch task** to change focus between active actions. Type `recipe` for the
current ingredient list. After completion, choose **Feedback** and enter a
rating from 1 to 5 with an optional comment. The session graph accepts
`submit_feedback` with `rating` and optional `comment` once per completed thread.
The demo uses in-memory checkpoints, so restarting it starts a new thread.

Source actions, amounts, heat, time and cues are assembled locally. To add
short beginner tips, enable `ENABLE_INSTRUCTION_TIPS=true` in the local
environment and restart the kernel. This allows one structured generation
per approved version per cooking session. Remaining instructions are refreshed
after an approved recipe change. Tips are advisory and checkpointed separately
from the recipe. A failed optional call leaves source guidance available.
Routine navigation never requests a model response.

### End-to-end evaluation

`evaluations/journeys.json` specifies inputs, expected outcomes and scripted
provider replies. Notebook 05 runs the session graph with an injected clock
and SQLite checkpoints. Notebook 04 compares matched conversations on OpenAI
and Ollama. Both default to scripted runs. Set `RUN_LIVE_JOURNEYS=True` in
04 only when ready for model calls and possible charges. Live comparisons
disable fallback and both modes hold vector search results empty to isolate
provider behaviour. Notebook 03 evaluates retrieval separately. Run the
comparison in its own kernel because it temporarily overrides provider settings.

Per-turn checks cover intent, tool calls, proposal isolation, approvals,
context, consistency and completion. Session totals include latency and
available usage and pricing. A missing cost is unknown. Scripted results test
workflow behaviour only. Use the independent reviewer sheet in 04 to rate
actionability, naturalness and unsupported claims against the source and
conversation. Unrated responses are excluded.

## Module map

| Location | Responsibility |
| --- | --- |
| `src/config/settings.py` | Paths, Wikibooks request limits, model names and options, collections and ranking parameters |
| `cookmate_schema.py` | Shared recipe models, metadata and process graph validation |
| `src/schemas/` | `modifications` defines operations and plans, `review` defines decisions and agent state, `cooking` defines sessions and timers, `state` defines graph channels, `events` and `search` define payloads, transitions and criteria |
| `src/ingestion/` | `india` validates the supplied manifest, fetches full source cards and caches structured recipes. Historical `wikibooks` and `extraction` pipelines remain available for notebooks and culinary knowledge. |
| `src/retrieval/` | `india` loads only ready active recipes and supplies hybrid candidates; `embeddings`, `qdrant`, `catalog` and `ranking` retain indexing, eligibility and diversity responsibilities. |
| `src/tools/` | `amounts`, `ingredients`, `edits`, `validation` and `summary` handle recipe operations. `registry` checks and orders plans, `history` manages versions, `sessions` tracks progress and timers, `scheduling` recommends work, `substitutions` matches reviewed swaps |
| `src/agents/` | `commands` handles offline requests, `planner` parses edits, `grounding` resolves references and amounts, `review` recommends and interprets, `guidance` prepares optional tips, `generation` answers from sources, `search` extracts criteria |
| `src/workflows/` | `review` runs the conversational loop, `state` transfers the approved session, `events` validates transitions and runs the cooking graph, `discovery` and `customization` cover discovery and preparation |
| `src/prompts/`, `src/skills/`, `src/utils/` | Model templates, review instructions, text normalization and UTC timestamps |
| `data/reference/`, `data/processed/` | Reviewed substitutions and the structured extraction saved in notebook cell 37 (zero-based), alongside the existing cleaned records |
| `tests/`, `examples/` | Isolated fixtures, offline and live checks, interactive review and an edit demonstration |
| `evaluations/` | `cases` holds datasets. `journeys` scores checkpointed conversations. `planner`, `retrieval`, `quality`, `similarity` and `substitutions` report metrics and diagnostics |

## Verification

Run the offline suite with `.venv/bin/python -m pytest -q tests`. Discovery tests
open a temporary copy of the existing Qdrant store.

Run live checks with `.venv/bin/python -m pytest -q tests/live.py` while Ollama
is serving the configured models. The defaults are `qwen3.5:4b` and
`qwen3-embedding:0.6b`. The environment variables `LLM_MODEL` and
`EMBEDDING_MODEL` override them.

## Recipe enrichment

Type `guidance` in notebook 06 to inspect available advisory notes. CookMate
retains the extracted recipe and attaches findings with separate provenance.
Use `sources` for supporting references. Notes tied to the original batch are
hidden after ingredients or instructions change.

Set `ENABLE_RECIPE_ENRICHMENT=true` in `.env` and restart the notebook kernel
to generate notes when selecting a recipe. This can call the configured
interactive model and the local embedding service. Live enrichment is off by
default. Cached notes are available in either mode.

Use the optional enrichment section in notebook 02 to prepare reports ahead of
time with the ingestion model, which defaults to Ollama. The cache is stored in
`data/.recipe_enrichment/` and includes the recipe identity and revision, model
configuration and skill version. Increment `RECIPE_ENRICHMENT_EVIDENCE_VERSION`
when refreshing the supporting corpus to invalidate older reports.

When a serving count is missing, uncertain or expressed as a number of pieces,
confirm the starting yield before entering a target serving count. The demo
also supports cooking the original quantities. Estimates never set the
scaling baseline. Missing safety-critical guidance stays unresolved.

## Recipe adaptations

Describe the ingredients you have and the result you want. CookMate can
preview coordinated swaps, such as replacing several aromatics with one
prepared blend. It checks the affected instructions, available equipment and
cooking progress before offering the preview. A technical staging error can
trigger one repair attempt for the existing proposal. Missing information
usually prompts a focused question. The current recipe changes only when you
accept the proposal.

Adaptations look up culinary techniques or comparable recipes when the
planner identifies a question that could affect the choice. A low-risk
proposal can use the recipe and general cooking knowledge without retrieval.
Small estimates for an already measured, flexible ingredient stay labelled
in the preview. Try asking for a less oily or crispier result, or describe
which piece of equipment you lack, to see the proposed trade-offs.

## Run the CookMate web app

Use the FastAPI server from this directory and the Next.js app from `code/`.
Install the Python dependencies with `pip install -r requirements.txt`. Generate
a shared secret with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
Set it as `COOKMATE_PROXY_SECRET` in the root `.env` and in `code/.env.local`.
In `code/.env.local`, set `COOKMATE_API_URL=http://127.0.0.1:8000` if using the local
default. These values are read by servers and stay out of the browser bundle.

Run `uvicorn src.api.main:app --host 127.0.0.1 --port 8000` in the Python
environment. Use one worker with the local Qdrant store and the SQLite
checkpointer. In another terminal, use the Node and pnpm versions in
`code/.mise.toml`, run `pnpm install --frozen-lockfile` from `code/`, and run
`pnpm dev`. Open the Next.js URL printed by the dev server. FastAPI serves the
OpenAPI documentation at `http://127.0.0.1:8000/docs`.

Next.js forwards the API calls with the verified Payload account ID or a signed
guest cookie. The browser remembers the current thread for that identity. The
Python service stores checkpoint revisions and event receipts in
`data/cookmate_sessions.sqlite`. The event route takes the existing
`{event, payload}` body plus `X-Expected-Revision` and `Idempotency-Key` headers.
On a revision conflict, read the thread before trying a new action.

The web app uses the Python catalog for recipes and the existing model and
embedding configuration for search, adaptations, and chat. Only ready records
from `cookmate_india_catalog_v1` appear in cards, Browse, search and cooking.
Time and diet filters require explicit source metadata; ingredient exclusion
filters remain conservative when verified absence is unavailable. Arbitrary
metadata overrides cannot reintroduce historical recipes. Payload-backed login
continues to use the Figma Cloud configuration when available. Cards use source
image URLs, with the existing visual fallback on absent or failed images. The
home page does not query Payload recipes. Source UUIDs remain the backend IDs.
Recipe units come from the approved backend recipe. Global
measurement conversion is not offered because the backend has no complete
conversion workflow. `convert_unit` was removed from the event registry because
it had no workflow handler. Cooking questions retain the current screen, and
the latest sourced answer exposes references in an optional Sources section.

### Web integration, accounts and persistence

Recipe overview and preparation now share the persistent right-side chat with
cooking. Ingredients appear as Essential, Can be substituted and Optional;
only source-declared options or approved recipe rules supply substitution notes.
The separate customization panel and ingredient checkboxes are removed.
After serving selection, one **Start cooking** click submits the existing
checklist confirmation and start events in order. Instructions expand inline;
separate duration badges and timer widgets are hidden on cooking screens.
Chat projects only user questions and replies, while full workflow history stays
in checkpoints. Unsupported questions offer clarification/cancellation and block
step advancement until resolved. Cancellation during an in-flight request waits
for it to finish safely before clearing any pending request.
Home says **You may want to try** and uses deterministic diversity sampling seeded
from the trusted user/guest identity, keeping picks stable across navigation,
new cooking threads and restarts for that identity.

Payload continues to own sign-in, account data, kitchen preferences and media.
LangGraph owns recipes under review, approvals, servings, checklists, cooking
steps, timers and feedback. Kitchen synchronization never sends workflow state
to Python. Legacy Payload/browser history is retained but is not displayed as
confirmed cooking history. The Saved screen shows only canonical catalog IDs;
saved versions must also belong to an owned session. Legacy unmapped favorites
remain stored and can be saved again from Browse. Profile preferences remain
editable; they are not automatically interpreted as backend dietary, allergy or
equipment constraints. Enter explicit requirements in discovery or review.

The API exposes these routes, proxied at the same paths by Next.js:

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/cookmate/health` | Service and catalog readiness |
| POST | `/api/cookmate/sessions` | Create a session, optionally from an owned saved revision |
| GET | `/api/cookmate/sessions/{id}` | Restore the committed session |
| POST | `/api/cookmate/sessions/{id}/events` | Validate and execute one existing workflow event |
| GET | `/api/cookmate/library` | Canonical recipes and owned, server-confirmed history |

Event retries reuse their original idempotency key and expected revision.
Conflicts reconcile the current session. Fetches have timeouts and failed
requests retain the last confirmed screen. Cooking reconciles on focus and every
15 seconds, while timer animation uses backend timestamps. API responses include
`X-Request-ID`; JSON request logs include phases, response type, recipe version,
latency and actual provider/model/fallback when a generation occurred. Existing
LLM diagnostics carry the same request ID. Request bodies, authorization headers,
account identifiers, messages and provider exception text are excluded from the
new API logs.

Inspect persistence without editing the database:

```sh
sqlite3 -readonly data/cookmate_sessions.sqlite 'SELECT id, revision, head FROM api_sessions;'
sqlite3 -readonly data/cookmate_sessions.sqlite 'SELECT session_id, revision FROM api_events ORDER BY revision DESC LIMIT 20;'
```

The checkpoint tables contain private session content. To inspect a particular
session safely, use the browser's same-origin GET session request or `/docs`
with the server authentication headers. Changing a Payload document or browser
kitchen record does not change a checkpoint.

### Verification

From the project root, using the existing environment:

```sh
.venv/bin/python -m pytest -q
cd code
pnpm exec tsc --noEmit --incremental false
pnpm exec oxfmt --check src/lib/api src/hooks 'src/app/(frontend)/cookmate.tsx' 'src/app/(frontend)/api/cookmate/[...path]/route.ts'
pnpm build
```

There is currently no frontend lint script or ESLint/Oxlint dependency. Oxfmt
checks formatting only. The Figma production build requires the connected Make
runtime; a local `FIGMA_EID` error is a missing execution context, not a reason
to replace Payload or add dummy platform credentials. Account sign-in, CMS media
and publishing must be verified in that runtime. No external deployment is part
of this integration.

The repeatable browser smoke test uses isolated SQLite data and mocked model
responses. It blocks both live model providers, uses ports 3088 and 8088, and
cleans up its servers. It requires Playwright and its Chromium browser available
in your development environment. From the project root:

```sh
.venv/bin/python tests/run_web_smoke.py
```

Optional environment variables are `NODE_BIN` (path to Node),
`PLAYWRIGHT_MODULE` (path to an existing Playwright package) and `CHROME_PATH`
(path to an installed Chrome executable). No paid API calls are used. Browser
coverage includes home, browse, conversational search, missing ingredient
proposals, rejection and approval, unknown starting yield, serving selection,
checklist, cooking chat, timers expiring across refresh, pause/resume, desktop
and mobile layout, completion, comments/rating, saved version reopening,
server-confirmed history and another session. Python tests additionally cover
adaptation/recovery, dependencies and parallel tasks, stale requests, duplicate
requests, session isolation, provider failures and metadata gaps.

Common local issues:

- A 503 from the proxy usually means the Python server is stopped, its URL is
  wrong, or the two servers do not have the same nonempty proxy secret.
- A 404 for an old thread can mean a different signed guest cookie/account owns
  it. Keep browser cookies and the SQLite file to resume the same identity.
- A 409 means the session changed or an action is no longer valid. The client
  reloads the confirmed session before another action.
- Empty filtered results can mean verified diet/time/exclusion metadata is
  absent. Browse still lists structured cookable recipes.
- Local Qdrant requires a single service process. Close a notebook holding its
  local store before starting FastAPI. Do not re-vectorize to fix a lock error.
- Provider unavailability produces a friendly workflow error. Retry from the
  confirmed screen when the configured service is available.

The frontend still uses one main presentation component. Its API contracts and
session synchronization are separate modules, but further visual component
extraction is optional technical debt. Global unit conversion, automatic
profile-driven recommendations, cross-account guest-session migration and a
production Figma environment are outside the currently verified journey.

### Exclusive catalog, random recommendations and cooking

Home returns four distinct random picks from the 200 active recipes, displayed
as a featured recipe plus three cards. Existing embedding diversity sampling
remains in place. Discover refreshes those picks. Browse initially displays 24
cards and Show more exposes the rest in batches of 24. Search combines the
application's local dense vectors with the supplied English descriptions and
term matching, then uses the existing diversity reranker.

Every displayed recipe is validated for guided cooking before being listed.
Selection uses the saved structured recipe without on-demand model extraction.
Serving quantities use the existing tools; explicit ingredient-linked measures
in instructions scale too, while heat, time and equipment capacities stay fixed.
Ambiguous source yields use the existing explicit baseline-confirmation flow.
Unknown quantities, temperatures and durations remain unspecified.

Sessions with historical recipe IDs or cached historical recommendations are
archived from the active UI. They remain in SQLite and are never deleted. The
frontend creates a fresh active-catalog session when it encounters one.
Checkpoints, version history, idempotency, chat, recovery, timers, pause/resume,
completion, feedback, accounts and the Figma design are retained.

Run the Indian catalog browser journey after ingesting the two-source sample:

```sh
COOKMATE_INDIA_SMOKE=1 .venv/bin/python tests/run_web_smoke.py
```

This uses two real cached source cards, isolated SQLite/Qdrant stores and
mocked conversation/search model outputs. Live generation providers are blocked.
It covers browsing, search, selection, servings, checklist, cooking, chat, timer,
pause/reload, mobile layout, completion and feedback. Real local retrieval and
all-200 guided session starts are recorded separately in
[verification results](docs/india-catalog-verification.json).
Historical smoke fixtures remain available for regression testing only.
