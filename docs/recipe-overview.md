# Recipe overview and completion

Recipe overview pages render FAQs when supplied, complementary dishes as catalog
links or plain mentions, and available alternative dishes as cards. Unavailable
alternatives remain plain mentions. Links use the existing recipe-selection
flow; opening a complementary dish after completion creates its own session.
`/?recipe=<catalog UUID>` also opens the referenced available recipe.

`resolve_dish_links` in `src/retrieval/india.py` resolves exact source URLs first,
then existing ready IDs, then unambiguous exact dish-name or URL-slug aliases.
It never adds recipes or guesses between ambiguous names. Source records in
Qdrant are unchanged; this enrichment applies to the existing detail response.

The overview's cooking plan is a short display outline, grouped by source
headings where available or by action keywords. It does not modify the recipe,
approved snapshots, detailed cooking instructions or the All instructions list.
Completion emphasizes serving and storage guidance, using the publisher extras
with source-card guidance as a fallback and removing exact duplicate passages.

The final Similar recipes section uses existing catalog embeddings. It returns
at most two other ready recipes in descending cosine similarity, strictly above
`SIMILAR_RECIPE_THRESHOLD` (0.5). `SIMILAR_RECIPE_COUNT` is 2. Both settings are in
`src/config/settings.py`. No embedding or generation calls are required.
The existing recipe-detail response adds `similar_recipes`, with ordinary card
fields and `similarity`. An empty list displays **This is a unique dish!**.

Local verification passed 232 Python tests and 67 subtests, TypeScript checking,
and desktop/mobile browser checks. Browser cases cover FAQ availability, linked
and unavailable complementary dishes, alternative cards/plain mentions,
completion-to-dish navigation, deep links, the compact outline, detailed cooking
and step media, two similarity results and the empty-result fallback. Similarity
fallback tests use controlled vectors in isolated Qdrant; live checks used the
existing stored vectors. Production deployment verification could not run
because the Figma CLI is unavailable.

```sh
.venv/bin/python -m pytest -q
cd code
pnpm exec tsc --noEmit
pnpm dev
```
