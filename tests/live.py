"""Live Ollama integration checks. Run explicitly with pytest tests/live.py."""

from copy import deepcopy
from functools import partial

from src.agents.review import AgentTools
from src.retrieval.catalog import RecipeCatalog
from src.schemas.events import INGREDIENTS, REVIEW
from src.schemas.review import initialise_agent_state
from src.schemas.state import initialise_cookmate_state
from src.tools.substitutions import prepare_substitutions
from src.tools.summary import get_recipe_summary
from src.workflows.customization import customize as run_customization
from src.workflows.customization import draft
from src.workflows.discovery import discover
from src.workflows.review import agent_turn
from tests.catalog import catalog_snapshot
from tests.fixtures import _version_example, amounts, review_state, scale4


def test_conversation():
    s = initialise_agent_state()
    tools = AgentTools(recipes=[_version_example()[0]])

    def turn(text, expected_status, expected_version):
        answer = agent_turn(s, text, tools=tools)
        print(f"\nYou: {text}")
        print(f"CookMate: {answer}")
        print("Status:", s["status"], "| Version:", s["recipe_version"])
        assert s["status"] == expected_status, (s["status"], s["decision"])
        assert s["recipe_version"] == expected_version
        assert s["recipe_history"].current_version == expected_version
        assert not any("error" in row for row in s["tool_results"]), answer
        return answer

    turn("Suggest a recipe", "reviewing", 0)
    original = s["draft_recipe"].model_dump()
    waiting = "awaiting_clarification"
    turn("Make it for four and use less paneer.", waiting, 0)
    pending = deepcopy(s["pending_request"])
    assert pending["identified_operations"] == [scale4]
    answer = turn("How much paneer is in the current draft?", waiting, 0)
    assert s["intent"] == "ask_question"
    assert "150" in answer
    turn("approve", waiting, 0)
    assert s["pending_request"] == pending
    assert s["draft_recipe"].model_dump() == original
    assert s["cooking_session"] is None
    turn("Use half the scaled amount of paneer.", "reviewing", 2)
    assert s["pending_request"] is None
    assert s["draft_recipe"].recipe.servings == "4"
    assert amounts(s["draft_recipe"])["paneer"] == ("150", "g")
    assert amounts(s["draft_recipe"])["greens"] == ("2", "bunch")
    turn("undo", "reviewing", 1)
    assert amounts(s["draft_recipe"])["paneer"] == ("300", "g")
    turn("redo", "reviewing", 2)
    assert amounts(s["draft_recipe"])["paneer"] == ("150", "g")
    turn("approve", "approved", 2)
    assert s["approved_recipe"] == s["draft_recipe"]
    assert s["cooking_session"].recipe_version == 2
    assert s["original_recipe"].model_dump() == original
    print("\nCONVERSATION TEST PASSED")


def test_live_substitutions():

    prepared, notes = prepare_substitutions({"demo": _version_example()[0]})
    customize = partial(
        run_customization, catalog=RecipeCatalog(recipes=prepared, reviewed_swaps=notes)
    )
    s = review_state()
    s = customize(s, "user_message", message="I don't have paneer. Replace it with tofu.")
    print(s["response"])
    if s["pending_proposal"]:
        s = customize(s, "accept_proposal", proposal_id=s["pending_proposal"]["proposal_id"])
        print(get_recipe_summary(draft(s)))
    s = review_state()
    s = customize(s, "user_message", message="Replace paneer with chocolate.")
    print(s["response"])
    assert s["pending_proposal"] is None


def test_live_discovery():
    with catalog_snapshot() as catalog:
        live = discover(initialise_cookmate_state(), "load_home", catalog=catalog)
        live = discover(live, "browse_recipes", catalog=catalog)
        live = discover(
            live,
            "user_message",
            message="Suggest a South Indian dish using brinjal",
            catalog=catalog,
        )
        assert live["recommendations"], "No recommendations returned."
        first = live["recommendations"][0]["recipe_id"]
        assert first in {462385, 7281}, "Expected one of the two Baingan Bartha recipes."
        live = discover(live, "select_recipe", recipe_id=first, catalog=catalog)
        assert live["phase"] == REVIEW


def test_discovery_to_review():
    with catalog_snapshot() as catalog:
        session = discover(initialise_cookmate_state(), "load_home", catalog=catalog)
        session = discover(
            session,
            "user_message",
            message="I want a South Indian dish with brinjal.",
            catalog=catalog,
        )
        assert session["recommendations"]
        selected_id = session["recommendations"][0]["recipe_id"]
        session = discover(session, "select_recipe", recipe_id=selected_id, catalog=catalog)
        assert session["phase"] == REVIEW
        session = run_customization(
            session,
            "user_message",
            message="What are the main ingredients in this recipe?",
            catalog=catalog,
        )
        session = run_customization(session, "missing_ingredients", catalog=catalog)
        assert session["phase"] == INGREDIENTS
