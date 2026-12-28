"""Guidance regressions exercise real checkpoints without model or retrieval services."""

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd
import pytest

from cookmate_schema import RecipeInstruction
from evaluations.journeys import evaluate_journeys, human_scores, session_metrics, waiting_recipe
from examples.review import _choices, _display, run_product_demo
from src.agents.guidance import prepare_tips
from src.agents.review import AgentTools
from src.config import settings
from src.tools.history import RecipeHistory
from src.tools.scheduling import cooking_schedule
from src.tools.sessions import (
    complete_step,
    start_session,
    start_timer,
    restore_cooking_session,
    pause_session,
    resume_session,
    start_step,
)
from src.workflows.events import cook
from tests.catalog import catalog_snapshot
from tests.test_events import _cooking_state

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _session(recipe):
    history = RecipeHistory(recipe)
    history.approve()
    return start_session(history)


def test_bonda_offers_only_current_step_until_filling_and_batter_ready():
    with catalog_snapshot() as catalog:
        recipe = catalog.recipes[96874]
        session = _session(recipe)
    assert 9 in session.available_next_steps
    initial = cooking_schedule(session)
    assert 9 in initial["deferred_steps"] and not initial["parallel"]
    stages = []
    for step in recipe.instructions:
        card = cooking_schedule(session)
        assert card["primary"]["step_id"] == step.step_id
        stages.append(card["stage"]["name"])
        complete_step(session)
    assert stages[6] == stages[7] and "batter" in stages[7]
    assert stages[-1] != stages[0] and session.recipe == recipe


def test_defer_early_oil_until_immediate_use_even_if_source_lists_it_first():
    recipe = waiting_recipe()
    recipe.instructions = [
        RecipeInstruction(step_id=sid, action=action, dependencies=deps, duration=None)
        for sid, action, deps in [
            (7, "Heat oil in a pan.", []),
            (3, "Dice the kohlrabi.", []),
            (21, "Fry the kohlrabi.", [3, 7]),
        ]
    ]
    session = _session(recipe)
    assert session.current_step == 3 and session.available_next_steps == [7]
    assert complete_step(session).current_step == 7
    start_timer(session, 600, now=NOW)
    assert cooking_schedule(session, now=NOW)["parallel"] is None
    assert complete_step(session).current_step == 21


@pytest.mark.parametrize(
    "case",
    [
        "shared bowl",
        "short wait",
        "no duration",
        "active heat",
        "same food",
        "unavailable tool",
        "dependent",
        "pending",
        "stirring",
        "another active",
    ],
)
def test_parallel_suggestions_respect_current_kitchen(case):
    recipe = waiting_recipe()
    first, second = recipe.instructions[:2]
    if case == "shared bowl":
        second.action = "Slice the kohlrabi into the bowl."
    if case == "no duration":
        second.duration = None
    if case == "active heat":
        first.action = "Let the pears simmer on the stove."
    if case == "same food":
        second.action = "Peel the pears."
        second.ingredient_ids = [1]
    if case == "unavailable tool":
        second.action = "Slice the kohlrabi with a knife."
    if case == "dependent":
        second.dependencies = [first.step_id]
    if case == "stirring":
        first.action = "Let the pears cool, stirring occasionally."
    session = _session(recipe)
    start_timer(session, 600, now=NOW)
    if case == "another active":
        start_step(session, 25)
    card = cooking_schedule(
        session,
        now=NOW + timedelta(seconds=420 if case == "short wait" else 0),
        equipment=["bowl"],
        pending=case == "pending",
    )
    assert card["parallel"] is None


def test_parallel_window_tracks_timer_and_resume_without_changing_eligibility():
    session = _session(waiting_recipe())
    assert cooking_schedule(session, now=NOW)["parallel"] is None
    start_timer(session, 600, now=NOW)
    assert cooking_schedule(session, now=NOW)["parallel"]["step_id"] == 25
    pause_session(session, now=NOW + timedelta(seconds=90))
    assert cooking_schedule(session, now=NOW)["parallel"] is None
    saved = restore_cooking_session(session.model_dump(mode="json"))
    resume_session(saved, now=NOW + timedelta(hours=1))
    assert cooking_schedule(saved, now=NOW + timedelta(hours=1))["parallel"]
    expired = cooking_schedule(saved, now=NOW + timedelta(hours=2))
    assert expired["timer_due"] and not expired["parallel"]
    assert saved.available_next_steps == [25] and not saved.completed_steps


def test_tip_generation_is_advisory_cached_and_bound_to_the_approved_version(monkeypatch):
    state = _cooking_state()
    monkeypatch.setattr(settings, "ENABLE_INSTRUCTION_TIPS", True)
    session = restore_cooking_session(state["cooking_session"])
    tip = "Look for a golden surface."
    result = json.dumps(
        {
            "tips": [
                {"step_id": 10, "tip": tip},
                {"step_id": 20, "tip": "Cook for 50 minutes."},
                {"step_id": 99, "tip": "Unknown action."},
            ]
        }
    )
    with patch.object(AgentTools, "_chat", return_value=result) as agent:
        prepare_tips(state, session)
        state["cooking_session"] = session.model_dump(mode="json")
        state = cook(state, "start_timer", step_id=10, seconds=30)
        assert state["response"]["data"]["schedule"]["primary"]["tip"] == tip
        restored = restore_cooking_session(state["cooking_session"])
        prepare_tips(state, restored)
        assert len(restored.instruction_tips) == 1
        assert agent.call_count == 1
        assert agent.call_args.args[1]["recipe"]["recipe"]["servings"] == "4"
        assert "300 g paneer" in " ".join(cooking_schedule(session)["primary"]["details"])
    assert restored.recipe_snapshot == session.recipe_snapshot


def test_malformed_optional_tips_do_not_block_navigation(monkeypatch):
    state = _cooking_state()
    monkeypatch.setattr(settings, "ENABLE_INSTRUCTION_TIPS", True)
    session = restore_cooking_session(state["cooking_session"])
    with patch.object(AgentTools, "_chat", return_value="bad data") as agent:
        prepare_tips(state, session)
        prepare_tips(state, session)
        agent.assert_called_once()
    assert not session.instruction_tips and session.current_step == 10


def test_guided_view_and_controls_do_not_reveal_future_tasks_or_undo_progress():
    state = _cooking_state()
    assert "Stage 1 of" in _display(state) and "Wash and chop" not in _display(state)
    assert not any(c.event == "start_step" for c in _choices(state))
    full = cook(state, "show_instructions")
    assert "Wash and chop" in _display(full) and "10." not in _display(full)
    advanced = cook(full, "complete_step", step_id=10)
    earlier = cook(advanced, "previous_step")
    assert "Earlier instruction" in _display(earlier)
    assert "complete_step" not in earlier["response"]["available_actions"]
    assert earlier["cooking_session"]["completed_steps"] == [10]
    returned = cook(earlier, "return_to_active")
    assert returned["cooking_session"]["current_step"] == 20
    with patch.object(AgentTools, "_chat", side_effect=AssertionError):
        waiting = cook(returned, "user_message", message="What can I do while waiting?")
    assert "Stay with" in _display(waiting) and "Wash and chop" not in _display(waiting)


def test_recovery_does_not_recommend_undoing_a_physical_action():
    state = _cooking_state()
    with (
        patch("src.workflows.events._retrieve_knowledge", return_value={"sources": []}),
        patch.object(
            AgentTools,
            "_chat",
            return_value=json.dumps(
                {
                    "options": ["Remove the dissolved salt."],
                    "reason": "Undo the addition.",
                    "source_numbers": [],
                }
            ),
        ) as agent,
    ):
        reply = cook(state, "problem", message="I accidentally added too much salt")
    assert "irreversible" in agent.call_args.args[0]
    assert not reply["pending_proposal"] and reply["response"]["type"] == "clarification"
    assert reply["recipe_history"] == state["recipe_history"]


def test_feedback_is_optional_and_bad_input_is_retryable(capsys):
    inputs = [
        "browse",
        "2",
        "1",
        "4",
        "1",
        "1",
        *(["done"] * 6),
        "feedback",
        "9",
        "4 Easy to follow",
        "exit",
    ]
    with patch("builtins.input", side_effect=inputs):
        run_product_demo()
    output = capsys.readouterr().out
    assert (
        "100%" in output and "Rate your experience" in output and "sharing your feedback" in output
    )


@pytest.mark.parametrize("provider", ["openai", "ollama"])
def test_offline_journeys(provider):
    with (
        patch("openai.OpenAI", side_effect=AssertionError),
        patch("ollama.Client.chat", side_effect=AssertionError),
        patch("ollama.embed", side_effect=AssertionError),
    ):
        turns = evaluate_journeys(provider=provider)
    scores = session_metrics(turns)
    assert turns.passed.all() and turns.ended.all(), turns.loc[~turns.passed].to_dict("records")
    assert scores.structured_validity.dropna().eq(1).all()
    assert scores.completion.dropna().all() and scores.cost_usd.isna().all()
    if provider == "openai":
        assert turns.fallback.dropna().tolist() == [True]
    ratings = turns.iloc[:1].assign(actionability=2, naturalness=1, unsupported_claim=0)
    marks = human_scores(turns, ratings)
    assert marks.rated.sum() == 1 and marks.actionability.dropna().item() == 2
    assert pd.isna(marks.unsupported_claim_rate).sum() == len(marks) - 1


def test_switching_focus_and_looking_back_preserve_active_timer():
    state = _cooking_state()
    timed = cook(state, "start_timer", step_id=10, seconds=180, now=NOW)
    parallel = cook(timed, "start_step", step_id=20, now=NOW)
    choice = next(c for c in _choices(parallel) if c.label == "Switch task")
    focused = cook(parallel, choice.event, now=NOW, **choice.payload)
    assert focused["cooking_session"]["current_step"] == 10
    assert focused["cooking_session"]["active_timers"] == timed["cooking_session"]["active_timers"]
    assert focused["cooking_session"]["completed_steps"] == []


def test_approved_revision_rebuilds_tips_once_and_discards_stale_explanations(monkeypatch):
    from evaluations.journeys import DATASET
    from src.tools.history import export_history
    from src.tools.sessions import export_cooking_session

    monkeypatch.setattr(settings, "ENABLE_INSTRUCTION_TIPS", True)
    state = _cooking_state()
    history = RecipeHistory(waiting_recipe(), recipe_id="salad")
    history.approve()
    state["recipe_history"] = export_history(history)
    session = start_session(history, session_id=state["session_id"])
    state["cooking_session"] = export_cooking_session(session)
    plan = next(
        row["fixtures"]["AdaptationDecision"]
        for row in json.loads(DATASET.read_text())["guided salad"]
        if "AdaptationDecision" in row.get("fixtures", {})
    )
    with patch.object(
        AgentTools,
        "_chat",
        side_effect=[
            json.dumps({"tips": [{"step_id": 55, "tip": "Scatter the chives evenly."}]}),
            json.dumps({"intent": "adaptation", "explicit_request": "Leave out the chives."}),
            json.dumps(plan),
            json.dumps({"tips": [{"step_id": 25, "tip": "Make the slices thin and even."}]}),
        ],
    ) as agent:
        prepare_tips(state, session)
        state["cooking_session"] = export_cooking_session(session)
        proposal = cook(state, "user_message", message="Leave out the chives.")
        assert agent.call_count == 3
        assert (
            proposal["cooking_session"]["instruction_tips"]
            == state["cooking_session"]["instruction_tips"]
        )
        accepted = cook(
            proposal, "accept_proposal", proposal_id=proposal["pending_proposal"]["proposal_id"]
        )
        assert agent.call_count == 4
        assert 55 not in agent.call_args.args[1]["requested_steps"]
        assert accepted["cooking_session"]["tips_version"] == 1
        assert [tip["step_id"] for tip in accepted["cooking_session"]["instruction_tips"]] == [25]
        assert "thin and even" in _display(cook(accepted, "complete_step", step_id=10))
        assert agent.call_count == 4
