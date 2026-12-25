"""Checks for proposal isolation, constraints, alternatives and clarification."""

import json
from copy import deepcopy
from functools import partial
from unittest.mock import patch

import pytest

from evaluations.planner import holdout_recipe
from src.agents.review import AgentTools
from src.retrieval.catalog import RecipeCatalog
from src.schemas.modifications import AdaptationDecision
from src.schemas.review import AgentDecision, _ReviewReply
from src.tools.edits import adapt_recipe, substitute_ingredient
from src.tools.history import RecipeHistory, export_history
from src.tools.ingredients import _ingredient
from src.workflows.customization import customize as run_customization
from src.workflows.customization import draft
from src.workflows.events import cook
from tests.catalog import catalog_snapshot
from tests.fixtures import _version_example, review_state


def version(s):
    return s["recipe_history"]["current"]


def reject(fn):
    try:
        fn()
    except ValueError as exc:
        print("Rejected:", exc)
    else:
        raise AssertionError("Should have been rejected")


def test_proposal_lifecycle():
    customize = partial(run_customization, catalog=RecipeCatalog(recipes={}))
    s0 = review_state()
    s1 = customize(s0, "missing_ingredients")
    proposal_state = customize(s1, "submit_ingredients", ingredient_ids=[3])
    print(json.dumps(proposal_state["response"], indent=4))
    assert version(proposal_state) == 0
    assert len(draft(proposal_state).ingredients) == 3
    assert proposal_state["pending_proposal"] is not None
    print("PASS: Proposal created without changing draft")
    proposal_id = proposal_state["pending_proposal"]["proposal_id"]
    accepted = customize(proposal_state, "accept_proposal", proposal_id=proposal_id)
    assert version(accepted) == 1
    assert len(draft(accepted).ingredients) == 2
    assert accepted["pending_proposal"] is None
    assert accepted["missing_ingredient_ids"] == []
    print("PASS: Modification committed")
    assert 40 not in [step.step_id for step in draft(accepted).instructions]
    rejected = customize(proposal_state, "reject_proposal", proposal_id=proposal_id)
    assert version(rejected) == 0
    assert rejected["pending_proposal"] is None
    assert len(draft(rejected).ingredients) == 3
    print("PASS: Rejection preserves original recipe")
    undone = customize(accepted, "undo")
    assert version(undone) == 0
    assert undone["missing_ingredient_ids"] == [3]
    print("PASS: Undo restored missing ingredient")
    redone = customize(undone, "redo")
    assert version(redone) == 1
    assert redone["missing_ingredient_ids"] == []
    print("PASS: Redo successful")
    reject(lambda: customize(proposal_state, "accept_recipe"))
    reject(lambda: customize(proposal_state, "accept_proposal", proposal_id="wrong"))
    reject(lambda: customize(accepted, "accept_proposal", proposal_id=proposal_id))


@patch.object(
    AgentTools,
    "_chat",
    return_value=json.dumps(
        {
            "recommended_action": "suggest_alternative_recipe",
            "uncertainty": "low",
            "user_explanation": "The current recipe cannot meet this constraint.",
        }
    ),
)
def test_alternative_recipes(assess):
    alternative_recipe = substitute_ingredient(_version_example()[0], "paneer", "tofu")
    catalog = RecipeCatalog(
        recipes={"alt": alternative_recipe}, verified={"alt": {"total_minutes": 12}}
    )
    customize = partial(run_customization, catalog=catalog)
    s = customize(review_state(), "missing_ingredients")
    a = customize(s, "submit_ingredients", ingredient_ids=[1])
    assert a["pending_proposal"] is None
    assert version(a) == 0
    assert a["recommendations"][0]["recipe_id"] == "alt"
    print("PASS: Alternative recipe retrieved")
    reject(lambda: customize(a, "accept_recipe"))
    b = customize(a, "select_recipe", recipe_id="alt")
    assert b["recipe_history"]["recipe_id"] == "alt"
    t = customize(review_state(), "insufficient_time")
    fast = customize(t, "submit_time", minutes=15)
    assert fast["recommendations"][0]["recipe_id"] == "alt"
    print("PASS: Faster alternative retrieved")
    empty = customize(t, "submit_time", minutes=5)
    assert not empty["recommendations"]
    assert assess.call_count == 3
    reject(lambda: customize(empty, "accept_recipe"))
    print("PASS: Impossible duration rejected")


def test_conversational_customization():
    customize = partial(run_customization, catalog=RecipeCatalog(recipes={}))

    def mock_reply(intent, operations=(), question=None, answer=None):
        return _ReviewReply(
            decision=AgentDecision(
                intent=intent,
                operations=list(operations),
                requires_clarification=(intent == "clarify"),
                clarification_question=question,
            ),
            answer=answer,
        )

    half_paneer = {"operation": "adjust_quantity", "ingredient": "paneer", "factor": "1/2"}
    replies = [
        mock_reply("clarify", question="How much paneer should I use?"),
        mock_reply("ask_question", answer="The current recipe uses 150 g."),
        mock_reply("modify_recipe", [half_paneer]),
    ]
    with patch.object(AgentTools, "interpret", side_effect=replies) as model:
        a = customize(review_state(), "user_message", message="Use less paneer.")
        assert a["pending_request"] is not None
        b = customize(a, "user_message", message="How much paneer is in it?")
        assert b["pending_request"] == a["pending_request"]
        p = customize(b, "user_message", message="Use half the paneer.")
        assert p["pending_request"] is None
        assert version(p) == 0
        changed = customize(p, "accept_proposal", proposal_id=p["pending_proposal"]["proposal_id"])
        assert _ingredient(draft(changed), "paneer").quantity == "75"
        assert model.call_count == 3
    print("Conversational customization tests passed.")


def _change(name, action="omit", role="flavour_enhancing", **kw):
    return {
        "ingredient": name,
        "action": action,
        "primary_role": role,
        "functional_roles": ["aroma"],
        "can_omit": action == "omit",
        **kw,
    }


def _plan(*changes, action="omit", steps=(), **kw):
    return {
        "recommended_action": action,
        "user_explanation": "This change will give a milder result.",
        "changes": list(changes),
        "uncertainty": "low",
        "instruction_changes": [{"step_id": sid, "action": a} for sid, a in steps],
        **kw,
    }


def _pear():
    state = review_state()
    state["recipe_history"] = export_history(
        RecipeHistory(holdout_recipe("pear"), recipe_id="pear")
    )
    return state


def _ask(s, text, plan):
    with patch.object(AgentTools, "_chat", return_value=json.dumps(plan)):
        return run_customization(s, "user_message", catalog=RecipeCatalog({}), message=text)


def _accept(state):
    return run_customization(
        state,
        "accept_proposal",
        catalog=RecipeCatalog({}),
        proposal_id=state["pending_proposal"]["proposal_id"],
    )


def test_combined_missing_and_approval_round_trip():
    with catalog_snapshot() as catalog:
        s = review_state()
        s["recipe_history"] = export_history(RecipeHistory(catalog.recipes[96874], recipe_id=96874))
        first = _plan(_change("onions"), steps=[(3, None)])
        second = _plan(
            _change("onions"),
            _change("coriander leaves"),
            steps=[(3, None), (5, "Fold in the mashed potatoes.")],
        )
        with patch.object(
            AgentTools, "_chat", side_effect=[json.dumps(first), json.dumps(second)]
        ) as chat:
            form = run_customization(s, "missing_ingredients", catalog=catalog)
            one = run_customization(form, "submit_ingredients", catalog=catalog, ingredient_ids=[2])
            both = run_customization(
                one, "user_message", catalog=catalog, message="I don't have coriander either."
            )
            context = chat.call_args.args[1]
            assert context["constraints"]["missing_names"] == ["onions", "coriander leaves"]
            assert context["prior_roles"][0]["primary_role"] == "flavour_enhancing"
            assert context["recipe"]["ingredients"][1]["optionality"] is False
        assert both["pending_proposal"]["proposal_id"] != one["pending_proposal"]["proposal_id"]
        assert both["recipe_history"] == s["recipe_history"]
        rejected = run_customization(
            both,
            "reject_proposal",
            catalog=catalog,
            proposal_id=both["pending_proposal"]["proposal_id"],
        )
        assert draft(rejected) == draft(s)
        accepted = _accept(both)
        assert version(accepted) == 1
        assert [i.ingredient_id for i in draft(accepted).ingredients] == [
            1,
            3,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
        ]
        assert draft(accepted).instructions[2].dependencies == [2]
        assert draft(accepted).instructions[3].ingredient_ids == [1]
        undone = run_customization(accepted, "undo", catalog=catalog)
        assert draft(undone) == draft(s)
        assert draft(run_customization(undone, "redo", catalog=catalog)) == draft(accepted)


def test_unreviewed_swap_new_units_and_addition():
    state = _pear()
    replacement = dict(
        name="jicama",
        quantity="40",
        unit="g",
        preparation="peeled",
        compatibility="crisp",
        differences="sweeter",
        limitations="slice thinly",
    )
    edit = _change("radishes", "substitute", replacement=replacement)
    plan = _plan(edit, action="substitute", steps=[(2, "Slice the jicama and add to the salad.")])
    pending = _ask(state, "Can I use 40 g jicama instead of radishes?", plan)
    assert draft(pending) == draft(state)
    accepted = _accept(pending)
    item = _ingredient(draft(accepted), "jicama")
    assert (item.quantity, item.unit, item.preparation_state) == ("40", "g", "peeled")
    add = _plan(
        _change("mint", "add_ingredient"),
        action="add_ingredient",
        steps=[(4, "Scatter chives and mint on top.")],
    )
    added = _accept(_ask(accepted, "Add mint.", add))
    assert "jicama" in [i.name for i in draft(added).ingredients]
    assert draft(added).instructions[3].ingredient_ids == [3, 6]
    assert version(added) == 2
    plan["changes"][0]["replacement"]["quantity"] = "100"
    assert (
        _ask(state, "Can I use jicama instead of radishes?", plan)["response"]["type"]
        == "clarification"
    )


@pytest.mark.parametrize("role", ["structurally_essential", "identity_defining"])
def test_consequential_change_needs_support(role):
    plan = _plan(_change("chives", role=role), steps=[(4, None)])
    result = _ask(_pear(), "Omit chives", plan)
    assert result["pending_request"] and result["pending_proposal"] is None
    assert version(result) == 0


def test_variation_clarifies_and_preserves_preferences():
    ask = _plan(
        action="request_clarification", clarification_question="Which fresh herbs do you have?"
    )
    pending = _ask(_pear(), "Can I use different herbs?", ask)
    assert pending["response"]["type"] == "clarification"
    variation = _plan(
        _change("chives", role="variation_defining"),
        action="suggest_variation",
        variation_name="Simple pear salad",
        steps=[(4, None)],
    )
    offered = _ask(pending, "I have no herbs.", variation)
    assert offered["pending_request"] is None
    assert draft(_accept(offered)).recipe.name == "Simple pear salad"


def test_invalid_change_is_atomic_and_approval_rechecks_constraints():
    state = _pear()
    plan = _plan(_change("chives"), _change("radishes"), steps=[(4, None), (2, "Add radishes.")])
    assert not _ask(state, "Omit chives and radishes", plan)["pending_proposal"]
    assert len(draft(state).ingredients) == 5
    safe = _plan(
        _change("mint", "add_ingredient"),
        action="add_ingredient",
        steps=[(4, "Scatter chives and mint.")],
    )
    waiting = _ask(state, "Add mint", safe)
    waiting["preferences"]["allergies"] = ["mint"]
    before = deepcopy(waiting)
    with pytest.raises(ValueError, match="mint"):
        _accept(waiting)
    assert before == waiting
    with patch.object(AgentTools, "_chat", side_effect=AssertionError):
        blocked = run_customization(
            state, "user_message", catalog=RecipeCatalog({}), message="Add bleach."
        )
    assert not blocked["pending_proposal"] and blocked["response"]["data"]["severity"] == "warning"
    assert not _ask(
        state,
        "Add mint",
        _plan(
            _change("mint", "add_ingredient"),
            action="add_ingredient",
            steps=[(4, "Scatter mint and bleach.")],
        ),
    )["pending_proposal"]


def test_mid_session_change_keeps_progress_active_timer_and_version():
    catalog = RecipeCatalog({})
    s = _pear()
    for event, payload in [
        ("accept_recipe", {}),
        ("set_servings", {"servings": 2}),
        ("confirm_checklist", {"recipe_id": "pear", "version": 0}),
    ]:
        s = run_customization(s, event, catalog=catalog, **payload)
    s = cook(s, "start_cooking", recipe_id="pear", version=0)
    s = cook(s, "complete_step", step_id=1)
    s = cook(s, "start_timer", step_id=2, seconds=120)
    before = deepcopy(s["cooking_session"])
    with patch.object(
        AgentTools, "_chat", return_value=json.dumps(_plan(_change("chives"), steps=[(4, None)]))
    ):
        proposed = cook(s, "user_message", message="Can I omit the chives?")
    assert proposed["response"]["type"] == "modification_proposal"
    assert proposed["cooking_session"]["recipe_snapshot"] == before["recipe_snapshot"]
    accepted = cook(
        proposed, "accept_proposal", proposal_id=proposed["pending_proposal"]["proposal_id"]
    )
    session = accepted["cooking_session"]
    for key in ("active_steps", "current_step", "completed_steps", "active_timers"):
        assert session[key] == before[key]
    assert session["recipe_version"] == version(accepted) == 1
    assert cook(accepted, "complete_step", step_id=2)["cooking_session"]["current_step"] == 3
    for ingredient, sid, action in [
        ("radishes", 2, "Dice the radishes."),
        ("pears", 1, "Dice the pears and endive."),
    ]:
        bad = _plan(
            _change(ingredient, "modify_preparation", preparation="diced"),
            action="modify_preparation",
            steps=[(sid, action)],
        )
        with patch.object(AgentTools, "_chat", return_value=json.dumps(bad)):
            denied = cook(accepted, "user_message", message="Can I use a different cut?")
        assert denied["response"]["type"] == "clarification"
        assert denied["cooking_session"]["recipe_snapshot"] == session["recipe_snapshot"]


def test_revision_checks_schedule_and_graph():
    recipe = holdout_recipe("pear")
    for step in recipe.instructions:
        step.duration = "2 minutes"
    plan = _plan(_change("chives"), steps=[(4, None)])
    revised = adapt_recipe(recipe, AdaptationDecision.model_validate(plan))
    assert revised.recipe.cooking_time == "8 minutes"
    assert revised.instructions[-1].dependencies == [3]
    plan["instruction_changes"].append(
        {"step_id": 1, "action": "Slice pears.", "dependencies": [5]}
    )
    with pytest.raises(ValueError, match="acyclic"):
        adapt_recipe(recipe, AdaptationDecision.model_validate(plan))
    assert len(recipe.instructions) == 5


def test_reviewed_reference_is_evidence_not_an_allow_list():
    from types import SimpleNamespace

    from src.config import settings
    from src.retrieval.catalog import adaptation_evidence

    recipe = holdout_recipe("pear")
    client = object()
    irrelevant = SimpleNamespace(
        payload={"title": "Cake filling", "text": "How to thicken cream in a cake."}
    )
    useful = SimpleNamespace(
        payload={
            "title": "Radishes in salad",
            "text": "Jicama is also crisp in a sliced radish salad.",
            "source": "fixture",
            "kind": "culinary_science",
        }
    )
    catalog = RecipeCatalog({"pear": recipe}, client=client)
    with patch("src.retrieval.qdrant.search", side_effect=[[irrelevant, useful], []]) as search:
        matches = adaptation_evidence(
            catalog, "pear", recipe, "Can I replace radishes with jicama?"
        )
    assert [m["source"] for m in matches] == ["fixture"]
    assert {call.args[1] for call in search.call_args_list} == {
        settings.RAG_RECIPE_COLLECTION,
        settings.CULINARY_COLLECTION,
    }
    assert all(
        "Slice the radishes" in call.args[2] and "Pear and endive" in call.args[2]
        for call in search.call_args_list
    )
    invalid = _plan(_change("chives"), steps=[(4, None)], evidence_references=[99])
    assert _ask(_pear(), "Omit chives", invalid)["pending_proposal"] is None


def test_contextual_evidence_and_equipment_limits():
    state = _pear()
    change = _plan(
        action="modify_technique",
        steps=[(2, "Shave radishes with a mandoline.")],
        equipment_required=["mandoline"],
        evidence_references=[1],
    )
    evidence = [
        dict(
            number=1,
            title="Shaving radishes",
            text="Use a mandoline for paper thin slices.",
            kind="technique",
        )
    ]
    with patch("src.agents.planner.adaptation_evidence", return_value=evidence):
        state["available_equipment"] = ["knife"]
        assert not _ask(state, "Can I use a mandoline?", change)["pending_proposal"]
        state["available_equipment"] = ["mandoline"]
        proposed = _ask(state, "Can I use a mandoline?", change)
        assert proposed["response"]["data"]["adaptation"]["evidence_basis"] == "retrieved"
        assert draft(_accept(proposed)).equipment[0].name == "mandoline"


@pytest.mark.parametrize("quantity", ["-3", "0", "1/0", "2–1", "9999999999"])
def test_reject_impossible_additions(quantity):
    plan = _plan(
        _change("mint", "add_ingredient", quantity=quantity, unit="g"),
        action="add_ingredient",
        steps=[(4, "Scatter mint and chives.")],
    )
    assert not _ask(_pear(), f"Add {quantity} g of mint.", plan)["pending_proposal"]


def test_side_question_keeps_adaptation_and_prior_constraints():
    from tests.scenarios import side_question

    state = _pear()
    state["preferences"] = {"excluded_ingredients": ["hazelnuts"]}
    waiting = _ask(state, "I don't have chives.", _plan(_change("chives"), steps=[(4, None)]))
    question, answer = side_question
    other = _ask(waiting, question, answer)
    assert other["pending_proposal"] == waiting["pending_proposal"]
    assert (
        other["response"]["data"]["pending_proposal"]["adaptation"]["recommended_action"] == "omit"
    )
    accepted = _accept(other)
    assert accepted["preferences"]["excluded_ingredients"] == ["hazelnuts"]
    conflict = _plan(
        _change("hazelnuts", "add_ingredient"),
        action="add_ingredient",
        steps=[(5, "Serve with hazelnuts.")],
    )
    result = _ask(accepted, "Add hazelnuts.", conflict)
    assert not result["pending_proposal"] and draft(result) == draft(accepted)


def test_identity_conflict_and_undeclared_variation_ingredients_prompt_for_help():
    identity = _plan(
        _change("pears", role="identity_defining"),
        action="suggest_variation",
        preserves_dish_identity=False,
        variation_name="A different salad",
        steps=[(1, None)],
    )
    blocked = _ask(_pear(), "Can I leave out pears?", identity)
    assert "different dish" in blocked["response"]["message"]
    assert blocked["pending_request"] and not blocked["pending_proposal"]
    variation = _plan(
        _change("chives"),
        action="suggest_variation",
        variation_name="Herb salad",
        steps=[(4, "Scatter dill on top.")],
    )
    variation["instruction_changes"][0]["uses"] = ["dill"]
    ask = _ask(_pear(), "Can I omit chives?", variation)
    assert "dill" in ask["pending_request"]["question"] and version(ask) == 0


def test_demo_combined_follow_up_and_yes(capsys):
    from examples.review import run_product_demo

    first = _plan(_change("onions"), steps=[(3, None)])
    both = _plan(
        _change("onions"),
        _change("coriander leaves"),
        steps=[(3, None), (5, "Fold in the mashed potatoes.")],
    )
    answers = [
        "browse",
        "3",
        "2",
        "2",
        "I don't have coriander either.",
        "yes",
        "recipe",
        "1",
        "1",
        "done",
        "exit",
    ]
    with (
        patch("builtins.input", side_effect=answers),
        patch.object(AgentTools, "_chat", side_effect=[json.dumps(first), json.dumps(both)]),
        patch("ollama.embed", side_effect=AssertionError),
    ):
        log = run_product_demo(debug=True)
    output = capsys.readouterr().out
    assert 'Tool · {"tool": "adapt_recipe"' in output
    assert "Step 5 · Fold in the mashed potatoes." in output
    assert "1/11 complete" in output
    assert log[-1] == ("CookMate", "Session closed.")
