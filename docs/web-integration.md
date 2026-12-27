# Web integration delivery

## Catalog update (2026-12-27)

The active app now exclusively uses the 200 Indian recipes in
`cookmate_india_catalog_v1`. See [current architecture, verification and commands](india-catalog-integration.md).
References below to older recipe counts and on-demand extraction describe the
historical integration; those collections remain stored but are inactive.

The Figma frontend uses a same-origin Next.js proxy, a validated TypeScript API
client and session hook, and the existing Python LangGraph workflows. The top
navigation, visual design and persistent cooking chat are retained. Payload
continues to handle account authentication, kitchen preferences and media.

## Files

New integration files across this task:

- `src/api/__init__.py`, `src/api/main.py`, `src/api/service.py`, `src/api/projection.py`
- `src/utils/request_log.py`
- `code/src/app/(frontend)/api/cookmate/[...path]/route.ts`
- `code/src/lib/api/client.ts`, `sessions.ts`, `types.ts`, `library.ts`
- `code/src/hooks/useCookMateSession.ts`, `code/src/lib/cooking-session.ts`
- `code/.env.example`
- `tests/test_api.py`, `tests/web_server.py`, `tests/run_web_smoke.py`, `tests/web_smoke.cjs`
- This document

Modified integration files:

- `.env.example`, `README.md`, `requirements.txt`
- `src/schemas/events.py`, `src/workflows/events.py`, `src/workflows/state.py`, `src/workflows/customization.py`
- `src/llm/client.py` (adds request correlation to existing diagnostics)
- `code/src/app/(frontend)/page.tsx`, `cookmate.tsx`, `kitchen-sync/route.ts`
- `code/src/lib/app-auth.ts`, `code/src/lib/kitchen.ts`

The `code/` export was untracked when work began and remains untracked. Files
have not been committed, pushed or externally deployed.

## Routes and connected features

`GET /api/cookmate/health` checks service readiness.
`POST /api/cookmate/sessions` creates or restores an owned saved revision into a
new session. `GET /api/cookmate/sessions/{id}` restores current state; optional
`?revision=N` reads an owned committed revision for validating Saved entries.
`POST /api/cookmate/sessions/{id}/events` applies a registered backend event using
an expected revision and idempotency key. `GET /api/cookmate/library` returns
canonical recipe cards and owner-scoped confirmed history. FastAPI `/docs`
documents the HTTP contract.

Connected flows include home recommendations, browse, conversational search,
recipe selection, ingredient/time requests, proposals and clarifications,
explicit approval/rejection, undo/redo, original-yield confirmation, scaling,
checklists, cooking dependencies, previous/live steps, instructions, timers,
pause/resume, conversational guidance and recovery, completion, feedback,
saved versions and cooking another recipe. The browser owns only presentation
state and references to server sessions. Backend recipes determine quantities,
steps and approved revisions. Media matching uses unique titles and ingredient
agreement, with a fallback when no reliable match exists.

## Verification results

- Python: **201 passed, 67 subtests passed** with the existing environment.
- Explicit TypeScript checking: passed.
- Oxfmt check on the API modules, hook, main UI and proxy: passed.
- Frontend linting: unavailable; no configured lint script or lint dependency.
- Production build: attempted; blocked by Figma-managed `FIGMA_EID` missing in
  the local shell. No dummy platform configuration was introduced.
- Browser: passed through actual Next.js, proxy, FastAPI and isolated SQLite,
  using mocked search/model responses with live providers blocked. Tested
  browse, conversational search, optional-ingredient rejection and approval,
  unknown source yield, scaling, checklist, cooking chat, timer expiry after
  refresh, pause/resume, desktop/mobile placement, completion, rating/comments,
  saved-version validation/reopening, server history and another session.
- FastAPI tests cover restart persistence, authorization, duplicate timers and
  approvals, stale versions, validation failures, provider failure preserving
  state, proposals, completion, feedback and owner-scoped history.
- Existing Python workflow tests cover adaptations, recovery, parallel steps
  and dependencies. These cases are not all browser-tested.

## Running locally

Use the Node/pnpm versions in `code/.mise.toml`. From the repository root:

```sh
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
cp code/.env.example code/.env.local
```

If `.env` or `code/.env.local` already exists, edit it rather than copying over
it. Set the same generated `COOKMATE_PROXY_SECRET` in both files and configure
the existing model provider on the Python server. Run these in two terminals:

```sh
# Terminal 1, repository root
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

```sh
# Terminal 2, repository root
cd code
pnpm install --frozen-lockfile
pnpm dev
```

Frontend: `http://localhost:3000`; FastAPI: `http://127.0.0.1:8000`;
OpenAPI: `http://127.0.0.1:8000/docs`.
README contains verification commands, optional browser runtime settings,
read-only SQLite inspection and troubleshooting.

## Limits

Figma production delivery, Payload sign-in and CMS-managed photographs require
the connected Make runtime and remain unverified locally. Real model quality,
including indirect air-fryer requests, is not established by mocked tests.
Backend proposal validation and explicit approval remain authoritative.

Global measurement conversion and automatic personalization have no complete
supported contract. Kitchen preferences remain stored and editable; they are
not silently applied as allergy or equipment constraints. Filtered results need
verified catalog metadata. Browse and discovery expose all 663 indexed recipes; guided cooking currently
has three pre-extracted recipes, with other indexed recipes prepared on selection. Guest
sessions remain scoped to the signed browser cookie; signing into an account
does not transfer guest ownership. Unmapped legacy Saved/History records are
retained in storage but omitted from verified views. Local Qdrant/SQLite uses
one API process. The main UI component remains large and can be extracted into
smaller presentation components in future work.

## Catalog expansion

Additional files: `src/retrieval/listings.py`, `code/src/lib/api/recipes.ts`,
`tests/test_full_catalog.py`. Catalog loading, discovery, ranking, public
projections, recipe library and the frontend now include indexed reference
recipes. The existing schema and approved cooking flow remain the gate for
starting guided cooking. Source recipes show ingredients/instructions when
available, source text otherwise, and attribution. They are not automatically
converted into validated cooking graphs. The home layout includes four picks
in total, one featured and three cards. `GET /api/cookmate/recipes?recipe_id=...`
is an additional read-only endpoint. Tests cover all 663 records, seeded diverse
selection, mixed integer/string identities, reference details, authorization and
semantic search using existing stored vectors. Browser checks cover pagination
through all 663 cards and desktop/mobile source views.

## Dynamic guided cooking follow-up

The earlier source-only limitation is superseded: selection now prepares a
recipe for guided cooking. New files are `src/ingestion/guided.py`,
`tests/test_guided.py`, `tests/web_guided_server.py` and `tests/web_guided.cjs`.
The existing recipe schema gains a backward-compatible source scaling field.
The source adapter, catalog, selection node, runtime extraction, quantity
scaling, frontend loading/error handling and test runner were updated.

UniTools source data converts deterministically; Wikibooks text uses the existing
extractor and runtime provider. Only successful validated conversions are
cached. Missing or invalid sources remain readable with a retry action, and
failed selection preserves the last confirmed session. Guided cooking retains
all existing approval, checklist, persistence and event validation. Source
records with unsupported nonlinear scaling currently use their original yield.

Verification for dynamic preparation: 208 Python tests and 67 subtests passed;
TypeScript and frontend formatting checks passed. All 501 UniTools sources were
converted, validated and used to initialize approved cooking sessions offline.
The isolated browser test completed both source paths with providers blocked.
The running local application also passed actual Carbonara preparation,
checklist, guided cooking, pause and refresh restoration without model calls.
Wikibooks model extraction quality across the remaining source texts has not
been verified live. Original source records and credits remain accessible from
the recipe detail screen.
