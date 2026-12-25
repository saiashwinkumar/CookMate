# CookMate

Run the modules from the project root with the existing Python environment.
The original `test.ipynb` remains a standalone record of the implementation.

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
The current snapshot has three collections.

| Collection | Contents |
| --- | --- |
| `wikibooks_recipes_v1` | 162 [Indian cookbook pages](https://en.wikibooks.org/wiki/Category:Indian_recipes), including regional subcategories. Numeric page IDs support the existing graph and benchmark. |
| `cookmate_recipes_pilot_v1` | The same 162 pages plus 501 [UniTools World Recipes](https://theunitools.com/data/unitools-recipes-v1.json) from release 2.0.0. Only records with known total minutes can match a time limit. |
| `cookmate_knowledge_pilot_v1` | 386 sections from [Wikibooks cooking techniques](https://en.wikibooks.org/wiki/Category:Cooking_techniques), 67 BCcampus passages, 10 individual table rows and one adapted gravy troubleshooting passage. |

The 81 technique pages include a wrapper for the standalone Microwaving article.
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
    recipes = search(client, settings.RAG_RECIPE_COLLECTION,
                     "Suggest an Italian pasta dish", max_minutes=30)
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
    state = discover(state, "select_recipe", catalog=catalog, recipe_id=7281)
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
| `src/ingestion/` | `wikibooks` collects recipes and parses techniques. `extraction` prepares UniTools and BCcampus documents, validates model output and loads the saved extraction |
| `src/retrieval/` | `embeddings` prepares chunks and vectors, `qdrant` indexes and queries, `catalog` matches revisions and constraints, `ranking` selects diverse groups and reranks results |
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
