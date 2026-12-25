"""Discovery graph integration with saved vectors and mocked language model outputs."""

from functools import partial
from itertools import combinations
from unittest.mock import patch

import numpy as np
import ollama

from src.schemas.search import RecipeSearchCriteria
from src.schemas.state import initialise_cookmate_state
from src.tools.history import restore_history
from src.workflows.discovery import discover as run_discovery
from tests.catalog import catalog_snapshot


def expect_rejection(discover, state, name, **payload):
    try:
        discover(state, name, **payload)
    except ValueError as exc:
        print("PASS — Rejected:", str(exc).splitlines()[0])
        return
    raise AssertionError(f"Unexpectedly accepted {name}")


def test_discovery():
    with catalog_snapshot() as data:
        discover = partial(run_discovery, catalog=data)
        catalog = data.recipes
        recipe_vectors = data.vectors

        s = initialise_cookmate_state()
        s = discover(s, "load_home")
        ids = [card["recipe_id"] for card in s["recommendations"]]
        assert 1 <= len(ids) <= 4
        assert len(ids) == len(set(ids))
        for i, j in combinations(ids, 2):
            a = recipe_vectors[i]
            b = recipe_vectors[j]
            similarity = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
            assert similarity < 0.80
        print("PASS: Homepage recommendations")
        s = discover(s, "browse_recipes")
        assert {row["recipe_id"] for row in s["recommendations"]} == set(catalog)
        print("PASS: Browse catalog")
        target = next(iter(catalog))
        query = catalog[target].recipe.name
        criteria = RecipeSearchCriteria(semantic_query=query)
        with (
            patch.object(
                ollama.Client, "chat", return_value={"message": {"content": criteria.model_dump_json()}}
            ),
            patch.object(
                ollama, "embed", return_value={"embeddings": [recipe_vectors[target].tolist()]}
            ),
        ):
            s = discover(s, "search_recipes", query=query)
            assert s["recommendations"][0]["recipe_id"] == target
            print("PASS: Recipe search")
            s = discover(s, "user_message", message=query)
            assert s["recommendations"][0]["recipe_id"] == target
            print("PASS: Conversational search")
        picked = s["recommendations"][0]["recipe_id"]
        review = discover(s, "select_recipe", recipe_id=picked)
        assert review["phase"] == "recipe_review"
        assert review["recipe_history"]["recipe_id"] == picked
        assert review["recipe_history"]["current"] == 0
        assert review["response"]["type"] == "recipe_preview"
        assert restore_history(review["recipe_history"]).draft_recipe == catalog[picked]
        print("PASS: Recipe selection")
        print("\nALL DISCOVERY TESTS PASSED")
        s = initialise_cookmate_state()
        expect_rejection(discover, s, "search_recipes", query="   ")
        expect_rejection(discover, s, "select_recipe", recipe_id="not-in-catalog")
        expect_rejection(discover, review, "load_home")
        missing = RecipeSearchCriteria(
            semantic_query="No matching recipe", dietary_preferences=["unavailable-test-tag"]
        )
        with (
            patch.object(
                ollama.Client, "chat", return_value={"message": {"content": missing.model_dump_json()}}
            ),
            patch.object(ollama, "embed") as embed,
        ):
            empty = discover(s, "search_recipes", query="No matching recipe")
            assert empty["recommendations"] == []
            assert empty["response"]["data"] == {"recipes": []}
            assert "select_recipe" not in empty["response"]["available_actions"]
            embed.assert_not_called()
        print("PASS: Empty retrieval handled correctly.")
