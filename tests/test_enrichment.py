"""Enrichment remains advisory through selection, caching and scaling."""

import json
from unittest.mock import patch

import numpy as np
import pytest

from src.config import settings
from src.ingestion.enrichment import enrich_catalog, enrich_recipe
from src.llm.base import ProviderError
from src.retrieval.catalog import RecipeCatalog
from src.workflows import build_session_graph, initialise_session, invoke_event
from tests.fixtures import _version_example


@pytest.fixture
def catalog():
    recipe, _ = _version_example()
    recipe.recipe.servings = None
    recipe.ingredients[2].quantity = None
    return RecipeCatalog({"paneer": recipe}, vectors={"paneer": np.array([1.0])})


def _finding(field, value, provenance="estimated", **kwargs):
    return {
        "field": field,
        "value": value,
        "provenance": provenance,
        "explanation": "Based on the size of this batch.",
        **kwargs,
    }


def _reply(*findings):
    return {
        "message": {"content": json.dumps({"findings": findings})},
        "model": "mock-model",
        "diagnostics": {"actual_provider": "ollama"},
    }


def _select(graph, thread):
    return invoke_event(graph, thread, "select_recipe", recipe_id="paneer")


def test_lazy_enrichment_preserves_original_and_is_cached_across_sessions(catalog, monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_RECIPE_ENRICHMENT", True)
    recipe = catalog.recipes["paneer"]
    original = recipe.model_dump()
    step_id = recipe.instructions[0].step_id
    source = {
        "number": 1,
        "title": "Onion preparation",
        "text": "Cut onions finely for quick cooking.",
        "credit": "Cookbook contributors",
        "license": "CC BY-SA 4.0",
    }
    findings = [
        _finding("servings", "About 2–3 servings"),
        _finding(
            "preparation",
            "Finely chop the onions",
            "retrieved",
            ingredient_index=2,
            step_id=step_id,
            reference_numbers=[1],
        ),
        _finding("quantity", "2 tbsp", ingredient_index=99),
        _finding("equipment", "A larger pan", "retrieved", reference_numbers=[5]),
        _finding("duration", "2 minutes", "derived", step_id=step_id),
    ]
    with (
        patch("src.ingestion.enrichment.chat", return_value=_reply(*findings)) as chat,
        patch("src.ingestion.enrichment.enrichment_evidence", return_value=[source]) as retrieve,
    ):
        graph = build_session_graph(catalog)
        thread = initialise_session(graph)
        assert chat.call_count == 0
        first = _select(graph, thread)["data"]["enrichment"]
        result = invoke_event(graph, thread, "accept_recipe")
        assert result["data"]["field"] == "base_servings"
        assert result["data"]["enrichment"] == first
        assert _select(graph, initialise_session(graph))["data"]["enrichment"] == first
        chat.assert_called_once()
        retrieve.assert_called_once()
        request = json.loads(chat.call_args.kwargs["messages"][1]["content"])
        assert request["recipe"]["ingredients"][0]["quantity"] == "150"
        assert request["candidate_gaps"]["unmeasured_ingredients"] == [2]
    assert [f["provenance"] for f in first["findings"]] == ["estimated", "retrieved"]
    assert first["sources"] == [{k: v for k, v in source.items() if k != "text"}]
    state = graph.get_state(thread).values
    assert json.loads(state["recipe_history"]["snapshots"][0]) == original
    assert catalog.recipes["paneer"].model_dump() == original


@pytest.mark.parametrize("stated", [None, "3–4", "8 pieces"])
def test_scaling_requires_explicit_confirmed_baseline(catalog, stated):
    catalog.recipes["paneer"].recipe.servings = stated
    graph = build_session_graph(catalog)
    thread = initialise_session(graph)
    _select(graph, thread)
    selection = invoke_event(graph, thread, "accept_recipe")
    assert "confirm_serving_baseline" in selection["available_actions"]
    assert "set_servings" not in selection["available_actions"]
    assert invoke_event(graph, thread, "set_servings", servings=6)["type"] == "error"
    assert (
        invoke_event(
            graph, thread, "confirm_serving_baseline", recipe_id="paneer", version=8, servings=3
        )["type"]
        == "error"
    )
    before = graph.get_state(thread).values["recipe_history"]
    confirmation = invoke_event(
        graph, thread, "confirm_serving_baseline", recipe_id="paneer", version=0, servings=3
    )
    assert confirmation["data"]["baseline_confirmation"]["provenance"] == "user_confirmed"
    assert "set_servings" in confirmation["available_actions"]
    assert graph.get_state(thread).values["recipe_history"] == before
    checklist = invoke_event(graph, thread, "set_servings", servings=6)
    assert checklist["type"] == "ingredient_checklist"
    assert checklist["data"]["ingredients"][0]["quantity"] == "300"
    assert "enrichment" not in checklist["data"]
    after = graph.get_state(thread).values["recipe_history"]
    assert after["snapshots"][0] == before["snapshots"][0]
    assert after["events"][-1]["operation"]["base_servings"] == 3


def test_ingestion_cache_reused_and_invalidated_by_revision_and_configuration(catalog, monkeypatch):
    with patch(
        "src.ingestion.enrichment.chat",
        return_value=_reply(
            _finding("servings", "About 2–3 servings"),
        ),
    ) as chat:
        offline = enrich_catalog(catalog, ["paneer"])["paneer"]
        assert chat.call_args.kwargs["ingestion"] is True
        selected = enrich_recipe(catalog, "paneer", generate=False)
        assert selected == offline
        catalog.recipes["paneer"].metadata.revision_id = 234
        assert enrich_recipe(catalog, "paneer", generate=False).findings[0].provenance == "unknown"
        revised = enrich_catalog(catalog)["paneer"]
        assert revised.cache_key != offline.cache_key
        monkeypatch.setattr(settings, "RECIPE_ENRICHMENT_EVIDENCE_VERSION", "new-corpus")
        assert enrich_catalog(catalog)["paneer"].cache_key != revised.cache_key
        assert chat.call_count == 3


def test_safety_sensitive_inferences_are_removed_and_provider_failure_is_not_cached(catalog):
    recipe = catalog.recipes["paneer"]
    recipe.ingredients[0].name = "chicken"
    step_id = recipe.instructions[0].step_id
    bad = _finding("doneness", "Cook until the outside looks golden.", step_id=step_id)
    with patch(
        "src.ingestion.enrichment.chat",
        side_effect=[
            ProviderError("timeout"),
            _reply(bad),
        ],
    ) as chat:
        first = enrich_recipe(catalog, "paneer")
        second = enrich_recipe(catalog, "paneer")
        assert chat.call_count == 2
    assert first.model is None
    assert second.model == "mock-model"
    doneness = next(f for f in second.findings if f.field == "doneness")
    assert doneness.provenance == "unknown"
    assert doneness.value is None and "golden" not in doneness.explanation


def test_single_cell_demo_exposes_guidance_and_separate_yield_confirmation(catalog, capsys):
    from contextlib import nullcontext

    from examples.review import run_product_demo

    with patch(
        "src.ingestion.enrichment.chat",
        return_value=_reply(
            _finding("servings", "About 2–3 servings"),
        ),
    ):
        enrich_catalog(catalog)
    answers = ["1", "accept_recipe", "guidance", "2", "3", "6", "exit"]
    with (
        patch("examples.review.catalog_snapshot", return_value=nullcontext(catalog)),
        patch("builtins.input", side_effect=answers),
        patch("src.ingestion.enrichment.chat", side_effect=AssertionError),
    ):
        run_product_demo()
    output = capsys.readouterr().out
    assert "Estimate · Servings · About 2–3 servings" in output
    assert "Starting yield confirmed as 3 servings" in output
    assert "300 g paneer" in output


def test_bonda_approximate_yield_stays_separate_from_the_source():
    from tests.catalog import catalog_snapshot

    with (
        catalog_snapshot() as catalog,
        patch("src.ingestion.enrichment.enrichment_evidence", return_value=[]),
        patch(
            "src.ingestion.enrichment.chat",
            return_value=_reply(
                {
                    "field": "servings",
                    "value": "About 2–3 servings",
                    "provenance": "estimated",
                    "explanation": "An approximate yield based on the potato filling and the size of each fritter.",
                }
            ),
        ) as model,
    ):
        recipe = catalog.recipes[96874]
        result = enrich_recipe(catalog, 96874)
        request = json.loads(model.call_args.kwargs["messages"][1]["content"])
    assert any(item["name"] == "potatoes" for item in request["recipe"]["ingredients"])
    assert result.findings[0].provenance == "estimated"
    assert "2–3" in result.findings[0].value
    assert recipe.recipe.servings is None
