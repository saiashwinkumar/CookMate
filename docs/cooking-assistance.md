# Source-linked cooking assistance

`src/ingestion/procedure.py` adds a normalization stage to Indian-catalog
ingestion. It classifies numbered source paragraphs, retains source wording,
and keeps the IDs of surviving primary actions. Supplementary paragraphs attach
to the preceding action only when their relationship is clear. Repeated endpoint
checks are folded into that action. Required actions in mixed paragraphs remain
intact. Serving-only closing paragraphs appear after cooking.

Publisher section labels (including Prep, Tempering, and accented headings) are
never numbered cooking actions. Serving paragraphs and leftover-storage guidance
live in separate fields, even when they contain several sentences. The article
parser retains the original recipe-card section labels for this distinction.

`src/ingestion/article_procedure.py` aligns numbered article paragraphs with
source-card actions in source order. It expands instructions with exact article
wording only when every group and every cooking action has a sufficiently clear
match. It preserves stable step IDs and stores article block citations alongside
the original card references. Ambiguous and multi-method alignments keep their
validated source-card prose.

The local LLM returns paragraph numbers through `ProcedureSelection`; it cannot
generate instructions or invent doneness tests. Ambiguous output falls back to
conservative source rules. Each resulting method passes Pydantic graph and recipe
validation before it is cached. Complete explicitly labeled alternatives require
sufficient source instructions and ingredient coverage; short appliance options
and alternatives that refer back to another method remain source notes.

```sh
# Cached cards only; no Qdrant lock. Reuses unchanged results.
.venv/bin/python -m src.ingestion.procedure
.venv/bin/python -m src.ingestion.procedure --refresh-extras
.venv/bin/python -m src.ingestion.procedure --llm --recipe-id RECIPE_UUID
# Omit --recipe-id to classify the whole catalog with the local model.
.venv/bin/python -m src.ingestion.procedure --llm
# During catalog ingestion, after stopping the backend that owns local Qdrant:
.venv/bin/python -m src.ingestion.india --procedure-llm --extras
```

Procedure caches live in `data/india_catalog/procedures/`. A changed converter
version or base recipe invalidates them. The original structured record and
article-extras fingerprint remain associated with the publisher revision.
Restart the backend after rebuilding procedures. Existing sessions retain their
approved recipe snapshots; start a new session to use a normalized procedure.
Selecting a method in recipe review creates a fresh draft and clears earlier
checklist/serving confirmation before approval.

## Pictures and advice

`src/ingestion/step_context.py` embeds individual tips, steps and photograph
context with the configured local embedding model. Tip cosine similarity must
reach 0.58 and pass ingredient, action and equipment checks. At most two are
persisted per step. Source paragraph references preserve photograph mappings
through step merges. Pictures require direct nearby source evidence or a
semantic score of at least 0.76 with a clear winning match. Multiple pictures may
belong to a step. Uncertain and alternative-method photographs are omitted.

Matches are stored in `data/india_catalog/step_context/`, keyed by source-page
hash, model and method fingerprint. Cooking requests perform no embedding or LLM
calls for this assistance. The current approved snapshot must still match the
source method, ingredients, equipment, conditions and step. Pure serving changes
are verified with the existing `scale_servings` implementation and retain step
photographs and quantity-independent advice. Advice containing absolute batch
measurements is omitted after scaling. Ingredient substitutions, changed methods,
and conflicting equipment still require fresh evidence. Photos shown for scaled
batches carry an original-batch note. No
publisher image is generated or altered. Images link back to their article.

Exact article-block references take precedence over semantic similarity for
photos. The overview exposes an expandable gallery of
all extracted process and finished-dish photographs, plus the full expert-tip
list. During cooking, photographs sit directly below the current action and
cosine-ranked tips appear in the same step panel, with at most two tips. A step
without a verified photograph has an explicit availability message. A failed image
load retains a direct link to the original photograph. Finished-dish photos do
not masquerade as pictures of an intermediate cooking action.

`--refresh-extras` reparses saved HTML and preserves previously verified model
annotations for the same page and recipe fingerprint. It makes no classification
calls. Use `src.ingestion.india --extras-parser-only` with the backend stopped to
publish this refreshed metadata into local Qdrant. Ordinary application startup
does not re-ingest the pages.

## Glossary sources

The 62 short definitions in `src/tools/glossary.py` are local beginner explanations
reviewed against the existing culinary knowledge collection. Definitions are
detected by term patterns, with specific overlapping terms taking precedence
(for example, deep-fry over fry, and chocolate tempering over spice tempering).
They expand inline and require no model calls during cooking.

Reviewed knowledge records include these publisher revisions, already present in
`cookmate_knowledge_pilot_v1`:

| Existing index entry | Source revision |
| --- | --- |
| Cooking Techniques: preparing, heating and preserving | [4478195](https://en.wikibooks.org/w/index.php?oldid=4478195) |
| Sautéing: overview and pan technique | [4233029](https://en.wikibooks.org/w/index.php?oldid=4233029) |
| Knife Skills | [4449065](https://en.wikibooks.org/w/index.php?oldid=4449065) |
| Bread Making | [4630570](https://en.wikibooks.org/w/index.php?oldid=4630570) |
| Tempering Chocolate | [4044406](https://en.wikibooks.org/w/index.php?oldid=4044406) |

Credit: Wikibooks contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The glossary uses condensed beginner explanations, rather than full passages.
The existing culinary retrieval collection remains unchanged.

## Local verification

All 200 cached source recipes (100 per publisher) loaded through the catalog
adapter. In isolated SQLite sessions, all 215 methods completed selection,
serving confirmation, checklist approval, cooking and completion: 3,327 step
completions with no failures. Jar/cup/bowl yields used the explicit serving
baseline confirmation flow. See [workflow results](cooking-assistance-verification.json).
This check used stub vectors in in-memory Qdrant and does not measure search
relevance. Earlier classifier verification covered two real local-LLM samples.
The latest catalog refresh used source rules; full-article expansion passed the
conservative alignment checks for the beetroot chutney recipe.

The full Python suite passed 228 tests and 67 subtests. TypeScript checking and
the browser flow passed for method selection, merged potato checks/corrections,
glossary expansion, publisher photographs, ranked tips and mobile layout.
`figma make verify-deploy` could not run because the Figma CLI is unavailable;
these are local checks, not production deployment verification.

The live beetroot publisher page was fetched with the authorized scraper and
matched against the cached card, article prose, expert tips and photographs.
The app exposes 13 cooking steps, two serving paragraphs, one storage paragraph,
all 17 photographs and all 12 extracted tips. All 15 process photographs map to
their steps; the frying and beetroot sautéing actions each have two photos.
An additional six-serving browser regression verifies inline photos, relevant
cosine-ranked tips, the original-batch note and the absence of the overview
gallery during cooking. Serving changes do not replace an ongoing session or
alter its cooking progress.

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
cd code
pnpm exec tsc --noEmit
pnpm dev
```
