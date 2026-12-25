"""Offline checks across registered operations, source ingestion and retrieval."""

import unittest
from contextlib import closing
from unittest.mock import patch
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient

from src.config import settings
from src.ingestion.extraction import bccampus_docs, section_chunks, unitools_docs
from src.ingestion.wikibooks import collect_recipes, technique_docs
from src.retrieval.qdrant import index_docs, search
from src.schemas.review import AgentDecision
from src.tools.registry import TOOL_REGISTRY
from src.tools.validation import validate_modified_recipe
from src.workflows.review import execute_plan
from tests.fixtures import (
    _version_example,
    amounts,
    fresh_review,
    half,
    omit,
    scale4,
    swap,
    total,
)


def test_tools():
    base, _ = _version_example()
    original = base.model_dump()
    a = amounts(base)
    cases = [
        (scale4, "4", {"paneer": ("300", "g"), "greens": ("2", "bunch"), "onions": ("1", None)}),
        (half, "2", {**a, "paneer": ("75", "g")}),
        (total, "2", {**a, "paneer": ("75", "g")}),
        (omit, "2", {k: v for k, v in a.items() if k != "onions"}),
        (swap, "2", {"tofu": ("150", "g"), "greens": a["greens"], "onions": a["onions"]}),
    ]
    for operation, expected_servings, expected_amounts in cases:
        args = operation.copy()
        tool_name = args.pop("operation")
        tool = TOOL_REGISTRY[tool_name]
        modified = tool(base, **args)
        assert base.model_dump() == original, f"{tool_name} mutated its input"
        assert modified.recipe.servings == expected_servings, tool_name
        assert amounts(modified) == expected_amounts, (
            tool_name,
            amounts(modified),
            expected_amounts,
        )
        report = validate_modified_recipe(modified)
        assert report["valid"], report["errors"]
        steps = {step.step_id: step for step in modified.instructions}
        if operation == omit:
            assert 40 not in steps
            assert steps[50].dependencies == [30]
        if operation == swap:
            assert "tofu" in steps[10].action.lower()
            assert "paneer" not in steps[10].action.lower()
        print("PASS:", tool_name)


def edit(*operations):
    return AgentDecision(
        intent="modify_recipe", operations=list(operations), requires_clarification=False
    )


def test_order_and_rollback():
    for operation, expected in [(half, "150"), (total, "75")]:
        s = fresh_review()
        decision = edit(operation, scale4)
        update = execute_plan(s, decision)
        assert s["recipe_version"] == 0
        executed_tools = [row["tool"] for row in update["tool_results"]]
        assert executed_tools == ["scale_servings", operation["operation"]]
        intermediate_amounts = [
            amounts(recipe)["paneer"][0] for recipe in update["intermediate_recipes"]
        ]
        assert intermediate_amounts == ["300", expected]
        assert update["recipe_version"] == 2
        assert amounts(update["draft_recipe"])["paneer"] == (expected, "g")
        print("PASS:", executed_tools)
        print("Intermediate amounts:", intermediate_amounts)
    bad_cases = [
        ({**omit, "ingredient": "paneer"}, "not explicitly optional"),
        ({**total, "unit": "ml"}, "Cannot change the unit"),
        ({**total, "ingredient": "butter"}, "Unknown"),
        ({"operation": "set_time_limit", "duration": "15 minutes"}, "Unsupported operation"),
    ]
    for bad_operation, reason in bad_cases:
        s = fresh_review()
        before = s["draft_recipe"].model_dump()
        with unittest.TestCase().assertRaisesRegex(ValueError, reason):
            execute_plan(s, edit(scale4, bad_operation))
        assert s["draft_recipe"].model_dump() == before
        assert s["recipe_history"].current_version == 0
        assert len(s["recipe_history"].versions) == 1
        assert s["tool_results"] == []
        print("PASS: Rejected", bad_operation)
    print("\nAll integration checks passed.")


def test_all_wikibooks_pages_include_regions_and_cached_revisions():
    def listing(category, namespace=102):
        if namespace == 14:
            return [{"title": "Category:Regional" if category == "Indian" else "Category:Indian"}]
        return [{"pageid": i} for i in (range(1, 22) if category == "Indian" else [21, 22])]

    with (
        patch("src.ingestion.wikibooks.get_recipe_list", side_effect=listing),
        patch("src.ingestion.wikibooks.fetch_recipe", side_effect=lambda i: {"pageid": i}) as fetch,
        patch("src.ingestion.wikibooks.time.sleep"),
    ):
        pages, failures = collect_recipes(["Indian"], cached=[{"pageid": 1, "revid": 13}])
        assert not failures and fetch.call_count == 21
        assert [page["pageid"] for page in pages] == list(range(1, 23))
        assert pages[0]["revid"] == 13
        assert collect_recipes(["Indian"], limit=2, cached=pages)[0] == pages[:2]


def test_technique_sections_keep_content_once():
    page = {
        "title": "Cookbook:Example",
        "pageid": 7,
        "revid": 15,
        "text": """<p>Cookbook | navigation</p><p>Overview text</p>
        <h2>Method<span class="mw-editsection">Edit</span></h2>
        <ul><li>Mix<ul><li>slowly</li></ul></li></ul>
        <h3>Advice</h3><dl><dd>Keep stirring</dd></dl>
        <h2>References</h2><p>Do not index</p>""",
    }
    docs = list(technique_docs(page))
    assert [r["text"] for r in docs] == ["Overview text", "Mix slowly", "Keep stirring"]
    assert docs[1]["key"] == "wiki:7:Method"
    assert all(doc["source"].endswith("oldid=15") for doc in docs)


def test_bccampus_boundaries_and_substitution_rows():
    assert list(section_chunks(["a" * 1200, "b" * 900])) == ["a" * 1200, "b" * 900]
    long = " ".join(["word"] * 1000)
    parts = list(section_chunks([long]))
    assert all(len(p) <= 1800 for p in parts) and " ".join(parts) == long
    xhtml = """
    <meta name="pb-title" content="Example"/><meta name="pb-authors" content="Author"/>
    <div class="chapter" id="chapter-baking"><h2 class="chapter-title">Baking</h2>
    <div class="chapter-ugc"><h1>Mixing</h1><p>Stir to combine.</p>
    <table><tr><th>Original</th><th>Original quantity</th><th>Replacement</th>
    <th>Replacement quantity</th><th>Application</th><th>Limitations</th></tr>
    <tr><td>A</td><td>10 g</td><td>B</td><td>20 g</td><td>Sauce</td><td>Cold only</td></tr>
    <tr><td>C</td><td>1 cup</td><td>D</td><td>2 cups</td><td>Soup</td><td>Hot</td></tr>
    </table></div></div>"""
    docs = bccampus_docs(xhtml)
    rows = [r for r in docs if r["kind"] == "substitution"]
    assert len(rows) == 2 and len({r["key"] for r in docs}) == 3
    assert rows[0]["original_quantity"] == "10 g" and rows[0]["replacement_quantity"] == "20 g"
    assert rows[0]["application"] == "Sauce" and rows[0]["limitations"] == "Cold only"
    assert "Soup" not in rows[0]["text"] and "Sauce" not in docs[-1]["text"]


def test_unitools_omits_incomplete_recipes_and_keeps_unknown_time():
    recipe = {
        "slug": "example",
        "country": "IT",
        "name": {"en": "Pasta"},
        "summary": {"en": "Summary"},
        "ingredients": [{"name": {"en": "Noodles"}}],
        "steps": [{"text": {"en": "Boil"}}],
        "prepMinutes": None,
        "cookMinutes": 10,
        "difficulty": "easy",
        "category": "Main",
        "diets": [],
    }
    data = {
        "countries": [{"code": "IT", "cuisine": {"en": "Italian"}}],
        "recipes": [recipe, {**recipe, "steps": []}, {**recipe, "ingredients": []}],
        "version": "1",
        "license": "Example",
        "attribution": "Test",
    }
    (doc,) = unitools_docs(data)
    assert doc["minutes"] is None and doc["recipe"] == recipe
    assert doc["credit"] == "Test" and doc["key"] == "unitools:example"
    assert doc["text"] == "Italian\nMain\nSummary\nNoodles\nBoil"
    data["recipes"].append(recipe)
    with unittest.TestCase().assertRaisesRegex(ValueError, "duplicate"):
        unitools_docs(data)


def test_instructed_search_and_idempotent_batches():
    recipes = settings.RAG_RECIPE_COLLECTION
    knowledge = settings.CULINARY_COLLECTION
    docs = [
        {"key": f"r:{i}", "title": "Recipe", "text": "Procedure", "minutes": minutes}
        for i, minutes in enumerate([30, 31, None])
    ]
    with (
        closing(QdrantClient(":memory:")) as client,
        patch("src.retrieval.embeddings.ollama.embed") as embed,
    ):
        embed.side_effect = lambda **kwargs: {"embeddings": [[1.0, 0.0] for _ in kwargs["input"]]}
        assert index_docs(client, recipes, docs, batch_size=2) == 3
        assert index_docs(client, recipes, docs) == 3
        assert embed.call_count == 2
        assert embed.call_args.kwargs["input"] == ["Recipe\nProcedure"]
        docs[1]["text"] = "Updated"
        assert index_docs(client, recipes, docs) == 3 and embed.call_count == 3
        assert index_docs(client, knowledge, [{"key": "k:1", "title": "Guide", "text": "Mix"}]) == 1
        (hit,) = search(client, recipes, "pasta", max_minutes=30)
        assert hit.id == str(uuid5(NAMESPACE_URL, "r:0"))
        assert hit.payload["embedding_model"] == settings.EMBEDDING_MODEL
        assert embed.call_args.kwargs["input"][0].startswith("Instruct: Find recipes")
        assert search(client, knowledge, "tadka")[0].payload["title"] == "Guide"
        assert "Find cooking guidance" in embed.call_args.kwargs["input"][0]
        assert all(call.kwargs["truncate"] is False for call in embed.call_args_list)
