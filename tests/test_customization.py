"""Checks for proposal isolation, constraints, alternatives and clarification."""

import json
from copy import deepcopy
from functools import partial
from unittest.mock import patch

import pytest

from evaluations.planner import holdout_recipe
from src.agents.review import AgentTools
from src.retrieval.catalog import RecipeCatalog
from src.schemas.modifications import AdaptationDecision, AdaptationObjective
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


_ADAPT = json.dumps({"decision": {"intent": "adaptation", "requires_clarification": False}})
def _cook_adapt(request):
    return json.dumps({"intent": "adaptation", "explicit_request": request})


def _ask(s, text, plan):
    replies = [json.dumps(plan)] if "decision" in plan else [_ADAPT, *([json.dumps(plan)] * 2)]
    with patch.object(AgentTools, "_chat", side_effect=replies):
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
            AgentTools, "_chat", side_effect=[json.dumps(first), _ADAPT, json.dumps(second)]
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
        assert draft(accepted).recipe.name == draft(s).recipe.name
        assert both["decision"]["consistency"]["status"] == "passed"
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
        AgentTools,
        "_chat",
        side_effect=[_cook_adapt("Leave out the chives."), json.dumps(_plan(_change("chives"), steps=[(4, None)]))],
    ):
        proposed = cook(s, "user_message", message="Leave out the chives.")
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
        request = f"Update the recipe to dice the {ingredient}."
        with patch.object(AgentTools, "_chat", side_effect=[
            _cook_adapt(request), json.dumps(bad),
            json.dumps({"answer": "Keep those already prepared as they are.", "source_numbers": []}),
        ]):
            denied = cook(accepted, "user_message", message=request)
        assert denied["response"]["type"] == "text"
        assert denied["pending_request"] is None and denied["pending_proposal"] is None
        assert "complete_step" in denied["response"]["available_actions"]
        assert denied["decision"]["validation"] == "cooking_progress"
        assert denied["cooking_session"]["recipe_snapshot"] == session["recipe_snapshot"]

    compound = _plan(
        action="substitute",
        steps=[(2, "Slice the cucumber and celery and add them to the salad.")],
        compound_replacements=[
            {
                "originals": [_role("radishes", "adjustable", "texture")],
                "replacements": [_component("cucumber"), _component("celery")],
            }
        ],
    )
    with patch.object(
        AgentTools, "_chat", side_effect=[
            _cook_adapt("Use cucumber and celery instead of radishes."), json.dumps(compound),
            json.dumps({"answer": "Keep the radishes in the current step.", "source_numbers": []}),
        ]
    ) as model:
        locked = cook(
            accepted, "user_message", message="Use cucumber and celery instead of radishes."
        )
    assert model.call_count == 3
    assert locked["response"]["type"] == "text"
    assert locked["decision"]["validation"] == "cooking_progress"
    assert locked["cooking_session"]["active_timers"] == session["active_timers"]
    assert locked["recipe_history"] == accepted["recipe_history"]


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
            catalog,
            "pear",
            recipe,
            "Can I replace radishes with jicama?",
            objective=AdaptationObjective(
                goal="Preserve the salad’s crunch.",
                focus=["radishes", "jicama", "crisp texture"],
                step_ids=[2],
                lookup="both",
                lookup_question="Which crisp vegetables work when sliced raw instead of radishes?",
            ),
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
    assert blocked["decision"]["validation"] == "technical"
    assert "different dish" not in blocked["response"]["message"]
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
        patch.object(
            AgentTools, "_chat", side_effect=[json.dumps(first), _ADAPT, json.dumps(both)]
        ),
        patch("ollama.embed", side_effect=AssertionError),
    ):
        log = run_product_demo(debug=True)
    output = capsys.readouterr().out
    assert 'Tool · {"tool": "adapt_recipe"' in output
    assert "Step 5 · Fold in the mashed potatoes." in output
    assert "1/11 complete" in output
    assert log[-1] == ("CookMate", "Session closed.")


def test_proposal_context_and_explicit_approval_after_refinement():
    start = _pear()
    first = _plan(_change("chives"), steps=[(4, None)])
    pending = _ask(start, "Leave out the chives.", first)
    verdict = {
        "decision": {"intent": "follow_up", "requires_clarification": False},
        "answer": "It will taste less oniony.",
    }
    with patch.object(AgentTools, "_chat", return_value=json.dumps(verdict)) as model:
        side = run_customization(
            pending,
            "user_message",
            catalog=RecipeCatalog({}),
            message="Will that affect the taste?",
        )
    context = model.call_args.args[1]
    assert context["pending_proposal"]["operations"][0]["ingredient"] == "chives"
    assert context["recent_messages"][-2]["content"] == "Leave out the chives."
    assert side["pending_proposal"] == pending["pending_proposal"]

    # The existing combined-missing scenario covers changes to ingredient constraints.
    refined = _ask(
        side,
        "Can we leave out the chives and add mint instead?",
        _plan(
            _change("chives"),
            _change("mint", "add_ingredient"),
            action="add_ingredient",
            steps=[(4, "Scatter mint on top.")],
        ),
    )
    assert refined["pending_proposal"]["proposal_id"] != pending["pending_proposal"]["proposal_id"]
    assert refined["recipe_history"] == start["recipe_history"]
    proposal = refined["pending_proposal"]
    assert proposal["request"].startswith("Leave out the chives.")
    reply = _ask(
        refined,
        "That sounds good to me.",
        {"decision": {"intent": "approval", "requires_clarification": False}},
    )
    assert (
        reply["pending_proposal"] == proposal and reply["recipe_history"] == start["recipe_history"]
    )
    assert version(_accept(reply)) == 1


def _component(name, **attrs):
    return {
        "name": name,
        "compatibility": "Suitable when used as described.",
        "differences": "Changes the flavour slightly.",
        "limitations": "Check the texture.",
        **attrs,
    }


def _role(name, primary_role="flavour_enhancing", *roles):
    return {"ingredient": name, "primary_role": primary_role, "functional_roles": list(roles)}


def test_many_to_one_replacement_rewrites_disjoint_steps_and_preserves_allergy_guard():
    state = _pear()
    plan = _plan(
        action="substitute",
        steps=[(2, "Add the radish and chive mix to the salad."), (4, None)],
        compound_replacements=[
            {
                "originals": [
                    _role("radishes", "adjustable", "texture", "colour"),
                    _role("chives", "optional", "aroma", "garnishing"),
                ],
                "replacements": [_component("radish and chive mix")],
            }
        ],
    )
    request = "I don't have radishes or chives. I have radish and chive mix."
    pending = _ask(state, request, plan)
    assert draft(pending) == draft(state)
    assert pending["pending_proposal"]["operations"][0]["replacements"] == ["radish and chive mix"]
    assert {r["ingredient"] for r in pending["role_assessments"]["roles"]} == {"radishes", "chives"}
    recipe = draft(_accept(pending))
    assert recipe.recipe.name == draft(state).recipe.name
    assert [step.step_id for step in recipe.instructions] == [1, 2, 3, 5]
    assert recipe.instructions[1].ingredient_ids == [6]
    assert recipe.instructions[-1].dependencies == [3]
    state["preferences"]["allergies"] = ["chives"]
    blocked = _ask(state, request, plan)
    assert blocked["decision"]["validation"] == "safety"
    assert blocked["response"]["data"]["severity"] == "warning"
    assert draft(blocked) == draft(state)


def test_one_to_many_replacement_stages_each_component_atomically():
    state = _pear()
    plan = _plan(
        action="substitute",
        steps=[(2, "Slice the cucumber and celery and add them to the salad.")],
        compound_replacements=[
            {
                "originals": [_role("radishes", "adjustable", "texture")],
                "replacements": [_component("cucumber"), _component("celery")],
            }
        ],
    )
    proposed = _ask(state, "Use cucumber and celery instead of the radishes.", plan)
    recipe = draft(_accept(proposed))
    assert [item.name for item in recipe.ingredients][-2:] == ["cucumber", "celery"]
    assert recipe.instructions[1].ingredient_ids == [6, 7]
    assert recipe.recipe.name == draft(state).recipe.name


def test_technical_repair_is_bounded_and_cannot_expand_the_plan():
    state = _pear()
    original = _plan(_change("chives"), steps=[(2, "Use radishes."), (4, "Scatter chives.")])
    corrected = _plan(_change("chives"), steps=[(4, None)])
    with patch.object(
        AgentTools, "_chat", side_effect=[_ADAPT, json.dumps(original), json.dumps(corrected)]
    ) as model:
        repaired = run_customization(
            state,
            "user_message",
            catalog=RecipeCatalog({}),
            message="Omit the chives.",
        )
    assert model.call_count == 3
    correction = model.call_args.args[1]
    assert "Step 4" in correction["correction"]
    assert correction["previous_result"]["changes"][0]["ingredient"] == "chives"
    assert draft(repaired) == draft(state)
    assert 4 not in [s.step_id for s in draft(_accept(repaired)).instructions]

    expanded = _plan(_change("radishes"), steps=[(2, None)])
    with patch.object(
        AgentTools, "_chat", side_effect=[_ADAPT, json.dumps(original), json.dumps(expanded)]
    ) as model:
        refused = run_customization(
            state,
            "user_message",
            catalog=RecipeCatalog({}),
            message="Omit the chives.",
        )
    assert model.call_count == 3
    assert refused["decision"]["validation"] == "technical"
    assert refused["pending_proposal"] is None and draft(refused) == draft(state)


def test_garnish_omission_normalizes_an_unneeded_rename():
    state = _pear()
    plan = _plan(
        _change("chives", role="optional"),
        steps=[(4, None)],
        action="suggest_variation",
        preserves_dish_identity=False,
        variation_name="Herb-free salad",
    )
    offered = _ask(state, "Leave off the chives.", plan)
    assert offered["pending_proposal"]["adaptation"]["recommended_action"] == "omit"
    assert draft(_accept(offered)).recipe.name == draft(state).recipe.name


def test_equivalent_preparation_of_defining_ingredient_keeps_dish_name():
    state = _pear()
    plan = _plan(
        _change(
            "pears",
            "substitute",
            role="identity_defining",
            replacement=_component("sliced pears", equivalent_form=True, quantity="2"),
        ),
        action="substitute",
        steps=[(1, "Arrange the sliced pears and endive.")],
        evidence_references=[1],
    )
    evidence = [
        {
            "number": 1,
            "title": "Preparing pears",
            "text": "Use 2 sliced pears for the pear and endive salad.",
        }
    ]
    with patch("src.agents.planner.adaptation_evidence", return_value=evidence):
        result = _ask(state, "Can I use 2 sliced pears instead of whole pears?", plan)
    changed = draft(_accept(result))
    assert changed.recipe.name == draft(state).recipe.name
    assert _ingredient(changed, "sliced pears").quantity == "2"

    plan["changes"][0]["replacement"] = _component("apples", equivalent_form=True, quantity="2")
    plan["instruction_changes"][0]["action"] = "Arrange the apples and endive."
    plan["evidence_references"] = []
    refused = _ask(state, "Can I use 2 apples instead?", plan)
    assert refused["decision"]["validation"] == "missing_information"


def test_independent_prep_can_be_reordered_without_releasing_downstream_tasks():
    recipe = holdout_recipe("pear")
    for step in recipe.instructions:
        step.duration = "2 minutes"
    recipe.instructions[0].action = "Slice the pears."
    recipe.instructions[1].action = "Slice the radishes."
    plan = _plan(action="modify_technique", steps=[(2, "Slice the radishes.")])
    plan["instruction_changes"][0]["dependencies"] = []
    with pytest.raises(ValueError, match="Step 3 still needs step 1"):
        adapt_recipe(recipe, AdaptationDecision.model_validate(plan))
    plan["instruction_changes"].append(
        {
            "step_id": 3,
            "action": "Dress with olive oil.",
            "dependencies": [1, 2],
        }
    )
    updated = adapt_recipe(recipe, AdaptationDecision.model_validate(plan))
    assert updated.instructions[1].dependencies == []
    assert updated.instructions[2].dependencies == [1, 2]
    assert updated.recipe.cooking_time == "8 minutes"


def test_safety_or_missing_information_does_not_get_technical_repair():
    state = _pear()
    plan = _plan(
        _change("mint", "add_ingredient", quantity="25", unit="g"),
        action="add_ingredient",
        steps=[(4, "Scatter chives and mint.")],
    )
    with patch.object(AgentTools, "_chat", side_effect=[_ADAPT, json.dumps(plan)]) as model:
        result = run_customization(
            state,
            "user_message",
            catalog=RecipeCatalog({}),
            message="Add some mint.",
        )
    assert model.call_count == 2
    assert result["decision"]["validation"] == "missing_information"
    assert result["pending_proposal"] is None
    assert "mint" in result["pending_request"]["question"]


def test_routine_preference_uses_recipe_context_and_marks_a_rounded_estimate():
    state = _pear()
    recipe = draft(state)
    _ingredient(recipe, "olive oil").quantity = "2"
    _ingredient(recipe, "olive oil").unit = "tbsp"
    state["recipe_history"] = export_history(RecipeHistory(recipe, recipe_id="pear"))
    plan = _plan(
        _change(
            "olive oil",
            "adjust_quantity",
            role="adjustable",
            quantity="1",
            unit="tbsp",
            quantity_estimated=True,
        ),
        action="adjust_quantity",
        steps=[(3, "Lightly dress the salad with olive oil.")],
        objective={
            "goal": "Reduce perceived oiliness",
            "focus": ["olive oil", "coating"],
            "step_ids": [3],
            "lookup": "none",
        },
        expected_impact={
            "taste": "Less rich",
            "texture": "A lighter coating",
            "cooking_time": "Unchanged",
        },
    )
    with patch("src.retrieval.qdrant.search", side_effect=AssertionError):
        proposed = _ask(state, "Make this less oily.", plan)
    assert proposed["response"]["type"] == "modification_proposal"
    assert "estimates" in " ".join(proposed["response"]["data"]["notes"])
    assert (
        proposed["response"]["data"]["adaptation"]["objective"]["goal"]
        == "Reduce perceived oiliness"
    )
    assert _ingredient(draft(proposed), "olive oil").quantity == "2"
    assert _ingredient(draft(_accept(proposed)), "olive oil").quantity == "1"

    plan["changes"][0]["functional_roles"] = ["binding"]
    blocked = _ask(state, "Make this less oily.", plan)
    assert blocked["decision"]["validation"] == "missing_information"
    assert blocked["pending_proposal"] is None


def test_goal_directed_lookup_uses_applicable_passage_and_retains_tradeoffs():
    from types import SimpleNamespace

    state = _pear()
    recipe = draft(state)
    catalog = RecipeCatalog({"pear": recipe}, client=object())
    initial = _plan(
        action="modify_technique",
        steps=[(2, "Cut the radishes into thin slices and toss them in.")],
        objective={
            "goal": "Keep the salad crisp",
            "focus": ["radishes", "crisp texture"],
            "step_ids": [2],
            "current_method": "slice the radishes",
            "proposed_method": "thin slicing",
            "lookup": "culinary",
            "lookup_question": "How does thin slicing affect raw radish texture?",
        },
        expected_impact={
            "taste": "Unchanged",
            "texture": "Thinner bites with a crisp edge",
            "cooking_time": "Similar preparation time",
        },
    )
    relevant = SimpleNamespace(
        payload={
            "title": "Slicing radishes",
            "text": "Thin slices of raw radishes keep their crisp texture.",
            "source": "fixture-radish",
            "credit": "CookMate fixture",
        }
    )
    irrelevant = SimpleNamespace(
        payload={
            "title": "Making meringue",
            "text": "A meringue forms a hard outer crust after drying.",
            "source": "fixture-meringue",
        }
    )
    with (
        patch.object(
            AgentTools,
            "_chat",
            side_effect=[
                _ADAPT,
                json.dumps(initial),
                json.dumps({**initial, "evidence_references": [1]}),
            ],
        ) as model,
        patch("src.retrieval.qdrant.search", return_value=[irrelevant, relevant]) as search,
    ):
        result = run_customization(
            state, "user_message", catalog=catalog, message="I want a crispier version."
        )
    assert model.call_args_list[1].args[1]["evidence"] == []
    refined = model.call_args.args[1]
    assert refined["evidence_lookup_complete"]
    assert [source["source"] for source in refined["evidence"]] == ["fixture-radish"]
    search.assert_called_once()
    assert "radish texture" in search.call_args.args[2]
    assert result["response"]["type"] == "modification_proposal"
    data = result["response"]["data"]
    assert data["sources"][0]["credit"] == "CookMate fixture"
    assert "crisp edge" in data["adaptation"]["expected_impact"]["texture"]
    assert draft(result) == recipe


def test_unavailable_retrieval_does_not_block_an_ordinary_method_change():
    state = _pear()
    plan = _plan(
        action="modify_technique",
        steps=[(2, "Cut the radishes into thin slices with a knife.")],
        equipment_required=["knife"],
        objective={
            "goal": "Use available equipment",
            "focus": ["radishes", "knife"],
            "step_ids": [2],
            "lookup": "culinary",
            "lookup_question": "How to slice radishes evenly with a knife?",
        },
    )
    with (
        patch.object(AgentTools, "_chat", side_effect=[_ADAPT, json.dumps(plan)]) as model,
        patch("src.retrieval.qdrant.search", side_effect=ConnectionError) as search,
    ):
        result = run_customization(
            state,
            "user_message",
            catalog=RecipeCatalog({"pear": draft(state)}, client=object()),
            message="I don't have a mandoline. I have a knife.",
        )
    search.assert_called_once()
    assert model.call_count == 2
    assert result["response"]["type"] == "modification_proposal"
    assert result["response"]["data"]["sources"] == []
    assert _accept(result)["response"]["type"] == "recipe_preview"


def test_objective_evidence_cannot_authorize_unavailable_equipment_or_safety_change():
    state = _pear()
    plan = _plan(
        action="modify_technique",
        steps=[(2, "Shave the radishes with a mandoline.")],
        equipment_required=["mandoline"],
        objective={
            "goal": "Prepare the radishes quickly",
            "focus": ["radishes", "mandoline"],
            "step_ids": [2],
            "lookup": "none",
        },
    )
    blocked = _ask(state, "I don't have a mandoline. Can we make this quicker?", plan)
    assert blocked["decision"]["validation"] == "feasibility"
    assert blocked["pending_proposal"] is None

    recipe = draft(state)
    recipe.ingredients[3].name = "chicken"
    recipe.instructions[1].action = "Fry the chicken."
    state["recipe_history"] = export_history(RecipeHistory(recipe, recipe_id="pear"))
    plan = _plan(
        action="modify_technique",
        steps=[(2, "Bake the chicken in the oven.")],
        equipment_required=["oven"],
        evidence_references=[1],
        objective={
            "goal": "Avoid frying",
            "focus": ["chicken"],
            "step_ids": [2],
            "current_method": "fry",
            "proposed_method": "bake",
            "lookup": "none",
        },
    )
    unrelated_reference = [
        {"number": 1, "kind": "recipe", "title": "Potatoes", "text": "Fry or bake the potatoes."}
    ]
    with patch("src.agents.planner.adaptation_evidence", return_value=unrelated_reference):
        blocked = _ask(state, "Can I bake the chicken in my oven to avoid frying?", plan)
    assert blocked["decision"]["validation"] == "missing_information"
    assert blocked["pending_proposal"] is None
    assert draft(blocked) == recipe


@pytest.fixture(scope="module")
def cookbook():
    with catalog_snapshot() as catalog:
        return catalog.recipes


def _source_state(cookbook, recipe_id):
    state = review_state()
    state["recipe_history"] = export_history(
        RecipeHistory(cookbook[recipe_id], recipe_id=recipe_id)
    )
    return state


def test_cookbook_ginger_and_garlic_swap_has_one_measured_paste(cookbook):
    state = _source_state(cookbook, 462385)
    plan = _plan(
        action="substitute",
        steps=[(3, "Sauté the ginger-garlic paste until fragrant.")],
        compound_replacements=[
            {
                "originals": [
                    _role("Ginger", "flavour_enhancing", "aroma"),
                    _role("Garlic", "flavour_enhancing", "aroma"),
                ],
                "replacements": [_component("ginger-garlic paste", quantity="1", unit="tsp")],
            }
        ],
    )
    proposed = _ask(
        state,
        "I have ginger-garlic paste. Use 1 tsp ginger-garlic paste instead of the ginger and garlic.",
        plan,
    )
    assert proposed["response"]["type"] == "modification_proposal"
    assert proposed["decision"]["consistency"]["status"] == "passed"
    assert draft(proposed) == draft(state)
    result = draft(_accept(proposed))
    item = _ingredient(result, "ginger-garlic paste")
    assert (item.quantity, item.unit) == ("1", "tsp")
    assert result.instructions[2].ingredient_ids == [item.ingredient_id]
    assert {"Ginger", "Garlic"}.isdisjoint(i.name for i in result.ingredients)
    assert result.recipe.name == draft(state).recipe.name


def test_bharta_omitting_coconut_still_uses_the_defining_eggplant(cookbook):
    state = _source_state(cookbook, 7281)
    plan = _plan(
        _change("fresh ground coconut", role="variation_defining"),
        action="suggest_variation",
        variation_name="Baingan Bartha (Eggplant with Chili)",
        preserves_dish_identity=True,
        steps=[
            (3, "Grind the chillies and coriander together in a food processor to make a paste."),
            (
                5,
                "Fold the chilli and coriander paste into the mashed eggplant with paneer/yoghurt and salt to taste.",
            ),
        ],
    )
    proposed = _ask(state, "Can we leave out the coconut in this bharta?", plan)
    modified = draft(_accept(proposed))
    assert modified.recipe.name.startswith("Baingan Bartha")
    assert "coconut" not in modified.model_dump_json().lower()
    assert (
        _ingredient(modified, "eggplant").ingredient_id in modified.instructions[4].ingredient_ids
    )


def test_bharta_without_brinjal_offers_a_different_dish(cookbook):
    state = _source_state(cookbook, 7281)
    plan = _plan(
        action="suggest_alternative_recipe",
        preserves_dish_identity=False,
        failure_reason="identity",
    )
    plan["user_explanation"] = (
        "Brinjal is the base of this bharta. Would you like to make a different vegetable dish?"
    )
    result = _ask(state, "I don’t have brinjal. Can we make this without it?", plan)
    assert result["decision"]["failure_reason"] == "identity"
    assert result["pending_proposal"] is None and draft(result) == draft(state)
    assert "Brinjal" in result["response"]["message"]


def test_bonda_without_baking_soda_explains_batter_change(cookbook):
    state = _source_state(cookbook, 96874)
    plan = _plan(
        action="request_clarification",
        failure_reason="missing_information",
        clarification_question="Do you have another leavener, or would you prefer a denser coating?",
    )
    plan["user_explanation"] = (
        "The soda helps this batter puff. Leaving it out can give the bonda a denser coating."
    )
    result = _ask(state, "I don't have baking soda.", plan)
    assert result["response"]["type"] == "clarification"
    assert "denser coating" in result["response"]["message"]
    assert result["pending_proposal"] is None and draft(result) == draft(state)


def test_less_oily_bonda_proposes_oven_method_with_dependencies(cookbook):
    state = _source_state(cookbook, 96874)
    plan = _plan(
        action="modify_technique",
        steps=[
            (9, "Lightly oil a baking pan."),
            (
                10,
                "Dip the filling balls in the batter and set them on the baking pan. Don't overcrowd the pan.",
            ),
            (11, "Bake the bonda in the oven until the coating is set and golden."),
        ],
        equipment_removed=["deep pan"],
        equipment_required=["oven", "baking pan"],
        objective={
            "goal": "Less oily coating",
            "focus": ["oil", "baking"],
            "step_ids": [9, 10, 11],
            "current_method": "deep fry",
            "proposed_method": "bake",
            "lookup": "none",
        },
        expected_impact={
            "taste": "Less rich",
            "texture": "Drier and less evenly crisp",
            "cooking_time": "May differ",
        },
    )
    plan["instruction_changes"][0]["dependencies"] = [6, 8]
    proposed = _ask(state, "Make this less oily. I have an oven and a baking pan.", plan)
    assert (
        "less evenly crisp"
        in proposed["response"]["data"]["adaptation"]["expected_impact"]["texture"]
    )
    modified = draft(_accept(proposed))
    assert modified.instructions[8].dependencies == [6, 8]
    assert all("deep pan" != item.name for item in modified.equipment)
    assert "oven" in modified.instructions[10].action
    assert modified.recipe.name == draft(state).recipe.name


def test_missing_tempering_oil_gets_a_labelled_advisory_amount(cookbook):
    state = _source_state(cookbook, 462385)
    ref = {"recipe_id": 462385, "version": 0}
    for event, payload in [
        ("accept_recipe", {}),
        ("set_servings", {"servings": 4}),
        ("confirm_checklist", ref),
    ]:
        state = run_customization(state, event, catalog=RecipeCatalog({}), **payload)
    state = cook(state, "start_cooking", **ref)
    state = cook(state, "complete_step", step_id=1)
    estimate = {
        "ingredient": "Oil",
        "step_id": 2,
        "quantity": "2",
        "unit": "tsp",
        "application": "pan_cooking_medium",
        "cue": "Look for a thin film across the pan.",
    }
    reply = {
        "intent": "quantity_guidance",
        "estimate": estimate,
        "answer": "Add more only if the pan needs it.",
    }
    with patch.object(AgentTools, "_chat", return_value=json.dumps(reply)) as model:
        result = cook(
            state, "user_message", message="How much oil do I start with for the tempering?"
        )
    model.assert_called_once()
    assert result["response"]["data"]["estimate"]["provenance"] == "estimated"
    assert "2 tsp" in result["response"]["message"] and "thin film" in result["response"]["message"]
    assert result["pending_proposal"] is None and draft(state) == draft(result)
    assert (
        result["cooking_session"]["completed_steps"] == state["cooking_session"]["completed_steps"]
    )


def test_consistency_audit_repairs_unlisted_input_without_rechecking_on_approval():
    state = _pear()
    first = _plan(_change("chives"), steps=[(4, None), (5, "Add dill.")])
    fixed = _plan(_change("chives"), steps=[(4, None), (5, "Serve chilled.")])
    audit = {
        "resolutions": [
            {"issue_id": 1, "conflict": True, "reason": "Dill is not in the ingredient list."}
        ]
    }
    with patch.object(
        AgentTools,
        "_chat",
        side_effect=[_ADAPT, json.dumps(first), json.dumps(audit), json.dumps(fixed)],
    ) as model:
        proposed = run_customization(
            state, "user_message", catalog=RecipeCatalog({}), message="Leave out the chives."
        )
        assert proposed["response"]["type"] == "modification_proposal"
        assert draft(proposed) == draft(state)
        assert model.call_args_list[2].args[1]["concerns"][0]["code"] == "unlisted_input"
        assert draft(_accept(proposed)).instructions[-1].action == "Serve chilled."
        assert model.call_count == 4


def test_preview_fingerprint_blocks_a_different_commit():
    proposed = _ask(_pear(), "Leave out the chives.", _plan(_change("chives"), steps=[(4, None)]))
    proposal = proposed["pending_proposal"]
    proposal["plan"]["instruction_changes"].append({"step_id": 5, "action": "Serve immediately."})
    before = deepcopy(proposed)
    with pytest.raises(ValueError, match="differs from the preview"):
        _accept(proposed)
    assert proposed == before


def test_unavailable_ingredient_cannot_be_reintroduced_by_a_later_plan():
    proposed = _ask(_pear(), "I don't have chives.", _plan(_change("chives"), steps=[(4, None)]))
    updated = _accept(proposed)
    plan = _plan(
        _change("chives", "add_ingredient"),
        steps=[(5, "Serve with chives.")],
        action="add_ingredient",
    )
    refused = _ask(updated, "Add chives as a garnish.", plan)
    assert refused["decision"]["validation"] == "feasibility"
    assert refused["pending_proposal"] is None
    assert draft(refused) == draft(updated)
