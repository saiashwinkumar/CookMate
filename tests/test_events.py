"""State round trips, phase restrictions and event guards."""

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from evaluations.experiments import replay_queries
from src.agents.commands import cooking_command
from src.retrieval.catalog import RecipeCatalog
from src.schemas.events import (
    COOK,
    DONE,
    FINAL,
    INGREDIENTS,
    RESPONSE_TYPES,
    REVIEW,
    SERVINGS,
    GraphResponse,
)
from src.schemas.review import AgentDecision
from src.schemas.state import initialise_cookmate_state
from src.tools.history import RecipeHistory, export_history
from src.tools.ingredients import _ingredient
from src.tools.sessions import complete_step, export_cooking_session, start_session
from src.workflows import (
    build_session_graph,
    initialise_session,
    invoke_event,
    open_session_graph,
)
from src.workflows.customization import customize
from src.workflows.events import build_cooking_graph, cook, validate_event
from src.workflows.review import agent_turn, request_clarification
from src.workflows.state import cooking_state, load_review, review_update
from tests.catalog import catalog_snapshot
from tests.fixtures import _version_example, compound_review, review_state
from tests.scenarios import (
    clarification_turns,
    cooking_answer,
    recovery_assessment,
    side_question,
)


def test_session_state():
    a = initialise_cookmate_state()
    b = initialise_cookmate_state()
    assert a["session_id"] != b["session_id"]
    a["preferences"]["diet"] = "vegetarian"
    assert b["preferences"] == {}
    print("PASS: Independent sessions")
    demo = compound_review()
    assert demo["recipe_version"] == 2
    agent_turn(demo, "undo")
    assert demo["recipe_version"] == 1
    print("PASS: Existing modification workflow")
    s = initialise_cookmate_state(demo["session_id"])
    s.update(review_update(demo), phase="recipe_review")
    saved = json.loads(json.dumps(s))
    restored = load_review(saved)
    assert restored["draft_recipe"] == demo["draft_recipe"]
    assert restored["recipe_version"] == 1
    print("PASS: State serialization")
    agent_turn(restored, "redo")
    assert restored["recipe_version"] == 2
    assert _ingredient(restored["draft_recipe"], "paneer").quantity == "75"
    assert saved["recipe_history"]["current"] == 1
    print("PASS: Redo after restoration")
    restored["user_input"] = "Use less paneer."
    decision = AgentDecision(
        intent="clarify",
        operations=[],
        requires_clarification=True,
        clarification_question=("How much paneer would you like?"),
    )
    restored["decision"] = decision
    restored.update(request_clarification(restored, decision))
    s.update(review_update(restored))
    waiting = load_review(json.loads(json.dumps(s)))
    assert waiting["status"] == "awaiting_clarification"
    assert waiting["pending_request"]["question"] == decision.clarification_question
    assert waiting["recipe_version"] == 2
    print("PASS: Pending clarification preserved")
    print("\nALL SESSION STATE TESTS PASSED")


def test_events():
    def send(s, name, **payload):
        return validate_event(s, {"event": name, "payload": payload})

    def reject(s, name, **payload):
        try:
            send(s, name, **payload)
        except ValueError:
            return
        raise AssertionError(f"Unexpectedly accepted: {name} {payload}")

    s = initialise_cookmate_state()
    assert send(s, "select_recipe", recipe_id=101)[1] == REVIEW
    reject(s, "unknown")
    reject(s, "load_home", extra=True)
    reject(s, "user_message", message="   ")
    reject(s, "start_cooking", recipe_id=101, version=0)
    recipe, _ = _version_example()
    h = RecipeHistory(recipe, recipe_id=101)
    s.update(phase=REVIEW, recipe_history=export_history(h))
    s["pending_request"] = {"question": "How much paneer?"}
    assert send(s, "user_message", message="75 g")[1] == REVIEW
    reject(s, "accept_recipe")
    s["pending_request"] = None
    s["pending_proposal"] = {"proposal_id": "p1", "recipe_id": 101, "base_recipe_version": 9}
    reject(s, "accept_proposal", proposal_id="p1")
    s["pending_proposal"] = None
    s["phase"] = INGREDIENTS
    reject(s, "submit_ingredients", ingredient_ids=[999])
    reject(s, "submit_ingredients", ingredient_ids=[1, 1])
    s["phase"] = SERVINGS
    for n in [0, -1, 2.5, "4", True]:
        reject(s, "set_servings", servings=n)
    assert send(s, "set_servings", servings=2)[1] == FINAL
    s.update(phase=FINAL, target_servings=2)
    ref = {"recipe_id": 101, "version": 0}
    reject(s, "start_cooking", **ref)
    s["checklist_for"] = ref
    assert send(s, "start_cooking", **ref)[1] == COOK
    h.approve(expected_version=0)
    c = start_session(h)
    s.update(
        phase=COOK, recipe_history=export_history(h), cooking_session=export_cooking_session(c)
    )
    reject(s, "finish_cooking")
    reject(s, "start_step", step_id=30)
    assert send(s, "complete_step", step_id=10)[1] == COOK
    complete_step(c, 10)
    s["cooking_session"] = export_cooking_session(c)
    reject(s, "complete_step", step_id=10)
    print("All event checks passed.")


def _cooking_state():
    catalog = RecipeCatalog({})
    servings = customize(review_state(), "accept_recipe", catalog=catalog)
    final = customize(servings, "set_servings", servings=4, catalog=catalog)
    ref = {"recipe_id": "demo", "version": 1}
    with TestCase().assertRaisesRegex(ValueError, "checklist"):
        cook(final, "start_cooking", **ref)
    confirmed = customize(final, "confirm_checklist", catalog=catalog, **ref)
    return cook(confirmed, "start_cooking", **ref)


def test_cooking_graph_dependencies_parallel_work_and_finish():
    with (
        patch("ollama.Client.chat", side_effect=AssertionError),
        patch("ollama.embed", side_effect=AssertionError),
    ):
        state = _cooking_state()
        assert state["phase"] == COOK and state["recipe_history"]["approved"] == 1
        assert state["cooking_session"]["session_id"] == state["session_id"]
        assert [(t["step_id"], t["status"]) for t in state["response"]["data"]["tasks"]] == [
            (10, "active"),
            (20, "available"),
        ]
        with TestCase().assertRaisesRegex(ValueError, "ready"):
            cook(state, "start_step", step_id=30)
        with TestCase().assertRaisesRegex(ValueError, "unfinished"):
            cook(state, "finish_cooking")
        parallel = cook(state, "start_step", step_id=20)
        first = cook(parallel, "complete_step", step_id=20)
        assert state["cooking_session"]["active_steps"] == [10]
        assert parallel["cooking_session"]["completed_steps"] == []
        assert first["phase"] == COOK and first["cooking_session"]["available_next_steps"] == []
        assert [t["step_id"] for t in first["response"]["data"]["tasks"]] == [10]
        with TestCase().assertRaisesRegex(ValueError, "active"):
            cook(first, "complete_step", step_id=20)
        second = cook(first, "complete_step", step_id=10)
        assert second["cooking_session"]["current_step"] == 30
        previous = cook(second, "previous_step")
        assert previous["response"]["data"]["step_id"] == 10
        assert previous["cooking_session"]["completed_steps"] == [20, 10]
        assert previous["cooking_session"]["active_steps"] == [30]
        state = cook(previous, "return_to_active")
        for sid in (30, 40, 50):
            state = cook(json.loads(json.dumps(state)), "complete_step", step_id=sid)
        assert state["phase"] == DONE and state["cooking_session"]["status"] == DONE
        assert state["cooking_session"]["current_step"] is None
        with TestCase().assertRaises(ValueError):
            cook(state, "complete_step", step_id=50)


def test_cooking_graph_timer_and_conversational_handoff():
    review = compound_review()
    agent_turn(review, "approve")
    state = cooking_state(review)
    assert state["cooking_session"]["recipe_snapshot"] == review["cooking_session"].recipe_snapshot
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    sid = state["cooking_session"]["current_step"]
    state = cook(state, "start_timer", step_id=sid, seconds=10, label="Test", now=start)
    state = cook(state, "pause_cooking", now=start + timedelta(seconds=3))
    assert state["response"]["data"]["timers"][0]["remaining"] == 7
    with TestCase().assertRaisesRegex(ValueError, "Resume"):
        cook(state, "complete_step", step_id=sid)
    later = start + timedelta(hours=1)
    state = cook(json.loads(json.dumps(state)), "resume_cooking", now=later)
    state = cook(state, "check_timers", now=later + timedelta(seconds=7))
    assert [t["label"] for t in state["response"]["data"]["expired"]] == ["Test"]
    assert state["cooking_session"]["completed_steps"] == []
    assert not cook(state, "check_timers")["response"]["data"]["expired"]
    assert review["cooking_session"].active_timers == []


def test_cooking_graph_question_and_recovery_approval():
    state = _cooking_state()
    base = state["cooking_session"]
    question = "What does simmering mean?"
    issue = "My gravy has lumps. How can I fix this?"
    with (
        catalog_snapshot() as catalog,
        replay_queries(aliases={issue: "How do I prevent lumps in gravy?"}),
        patch("src.agents.review.AgentTools._chat") as chat,
    ):
        chat.return_value = json.dumps(cooking_answer)
        answer = cook(state, "question", client=catalog.client, message=question)
        assert answer["response"]["type"] == "text"
        assert "Simmering" in answer["response"]["data"]["sources"][0]["title"]
        context = chat.call_args.args[1]
        assert context["current_step"]["step_id"] == 10
        assert context["recipe"]["servings"] == "4"
        assert context["ingredients"][0]["quantity"] == "300"
        assert answer["cooking_session"]["completed_steps"] == []
        chat.side_effect = [json.dumps({"intent": "problem", "explicit_request": "How can I fix this?"}),
                            json.dumps({**recovery_assessment, "uncertainty": "low"})]
        waiting = cook(answer, "user_message", client=catalog.client, message=issue)
        assert waiting["response"]["type"] == "recovery_proposal"
        proposal = waiting["pending_proposal"]
        assert proposal["step_id"] == 10 and proposal["sources"]
        assert waiting["cooking_session"]["modification_history"] == base["modification_history"]
        assert waiting["recipe_history"] == state["recipe_history"]
        chat.side_effect = None
        waiting = cook(waiting, "question", client=catalog.client, message=question)
        assert waiting["pending_proposal"] == proposal
        with TestCase().assertRaisesRegex(ValueError, "pending"):
            cook(waiting, "problem", message=issue, client=catalog.client)
    with TestCase().assertRaisesRegex(ValueError, "pending"):
        cook(waiting, "complete_step", step_id=10)
    with TestCase().assertRaisesRegex(ValueError, "matching"):
        cook(waiting, "accept_proposal", proposal_id="wrong")
    pid = proposal["proposal_id"]
    for key, value in [("step_id", 20), ("session_id", "different"), ("base_recipe_version", 5)]:
        stale = {**waiting, "pending_proposal": {**proposal, key: value}}
        with TestCase().assertRaises(ValueError):
            cook(stale, "accept_proposal", proposal_id=pid)
    declined = cook(waiting, "reject_proposal", proposal_id=pid)
    assert declined["pending_proposal"] is None
    assert declined["cooking_session"]["modification_history"] == base["modification_history"]
    accepted = cook(json.loads(json.dumps(waiting)), "accept_proposal", proposal_id=pid)
    c = accepted["cooking_session"]
    assert c["modification_history"][-1]["instruction"] == recovery_assessment["options"][0]
    assert c["recipe_snapshot"] == base["recipe_snapshot"]
    assert c["completed_steps"] == [] and c["active_steps"] == [10]
    assert accepted["pending_proposal"] is None
    with TestCase().assertRaises(ValueError):
        cook(accepted, "accept_proposal", proposal_id=pid)


def test_cooking_graph_unsupported_recovery_and_service_failure():
    state = _cooking_state()
    with (
        catalog_snapshot() as catalog,
        replay_queries(),
        patch("src.agents.review.AgentTools._chat") as chat,
    ):
        chat.return_value = json.dumps(
            {"options": [], "reason": "What did you see?", "source_numbers": []}
        )
        result = cook(
            state, "problem", message="How do I prevent lumps in gravy?", client=catalog.client
        )
        assert result["response"]["type"] == "clarification" and not result["pending_proposal"]
        chat.return_value = json.dumps({"answer": "Ungrounded", "source_numbers": [999]})
        with TestCase().assertRaisesRegex(ValueError, "unavailable source"):
            cook(state, "question", message="What is tadka?", client=catalog.client)
    with (
        catalog_snapshot() as catalog,
        patch("src.workflows.events.search", side_effect=ConnectionError),
        patch("src.agents.review.AgentTools._chat", return_value=json.dumps({"answer": "Tadka is tempering spices.", "source_numbers": []})),
    ):
        failed = cook(state, "question", message="What is tadka?", client=catalog.client)
        assert failed["response"]["type"] == "text"
        assert failed["response"]["message"] == "Tadka is tempering spices."
        assert "complete_step" in failed["response"]["available_actions"]


def test_cooking_controls_and_pan_hazard():
    state = _cooking_state()
    assert cooking_command("back", step_id=10) == ("previous_step", {})
    assert cooking_command("timer 60", step_id=10) == (
        "start_timer",
        {"step_id": 10, "seconds": 60},
    )
    assert cooking_command("approve", step_id=10, proposal_id="p") == (
        "accept_proposal",
        {"proposal_id": "p"},
    )
    assert cooking_command("should I approve?", step_id=10, proposal_id="p")[0] == "user_message"
    with TestCase().assertRaises(ValueError):
        cooking_command("approve", step_id=10)
    with (
        patch("ollama.Client.chat", side_effect=AssertionError),
        patch("ollama.embed", side_effect=AssertionError),
    ):
        result = cook(state, "user_message", message="The seeds are burning in my pan.")
        assert result["response"]["type"] == "text"
        assert result["response"]["data"]["severity"] == "warning"
        assert not result["pending_proposal"]
        assert result["cooking_session"]["completed_steps"] == []


def test_cooking_graph_edges():
    edges = {(e.source, e.target) for e in build_cooking_graph().get_graph().edges}
    for path in [
        ("cooking_event", "record_completion", "calculate_available_steps", "finish_cooking"),
        ("calculate_available_steps", "display_available_tasks"),
        ("cooking_event", "view_earlier_instruction"),
        ("cooking_event", "manage_timer"),
        ("cooking_event", "retrieve_cooking_knowledge", "answer_using_current_context"),
        (
            "cooking_event",
            "evaluate_recovery_options",
            "prepare_recovery_proposal",
            "request_user_approval",
        ),
    ]:
        assert set(zip(path, path[1:])) <= edges


def _turn(graph, config, event, **payload):
    response = invoke_event(graph, config, event, **payload)
    assert set(response) == {"type", "message", "data", "available_actions"}
    assert GraphResponse.model_validate_json(json.dumps(response)).type in RESPONSE_TYPES
    snapshot = graph.get_state(config)
    assert snapshot.next == () and snapshot.values["response"] == response
    assert snapshot.values["session_id"] == config["configurable"]["thread_id"]
    return response


def test_checkpointed_proposal_reopens_and_survives_side_question():
    with TemporaryDirectory() as directory, catalog_snapshot() as catalog:
        path = Path(directory) / "checkpoints.sqlite"
        with open_session_graph(catalog, path) as graph:
            config = initialise_session(graph, "first")
            cards = _turn(graph, config, "browse_recipes")
            assert cards["type"] == "recipe_cards" and cards["data"]["recipes"]
            assert _turn(graph, config, "browse_recipes") == cards
            preview = _turn(graph, config, "select_recipe", recipe_id=7281)
            assert preview["type"] == "recipe_preview" and preview["data"]["version"] == 0
            choices = _turn(graph, config, "missing_ingredients")
            assert choices["type"] == "multi_select"
            assert choices["available_actions"] == ["submit_ingredients", "question", "cancel"]
            assert len(choices["data"]["options"]) == len(choices["data"]["ingredient_ids"])
            assert _turn(graph, config, "cancel")["type"] == "recipe_preview"
            _turn(graph, config, "missing_ingredients")
            preview = _turn(graph, config, "submit_ingredients", ingredient_ids=[5])
            assert preview["type"] == "modification_proposal"
            pending = graph.get_state(config)
            assert pending.values["recipe_history"]["current"] == 0
            assert "history" not in preview["data"]
            assert "user_message" in preview["available_actions"]
            original_id = preview["data"]["proposal_id"]

        with open_session_graph(catalog, path) as graph:
            config = initialise_session(graph, "first")
            assert graph.get_state(config).config == pending.config
            other = initialise_session(graph, "second")
            assert graph.get_state(other).values["recipe_history"] is None
            question, answer = side_question
            with patch(
                "ollama.Client.chat", return_value={"message": {"content": json.dumps(answer)}}
            ):
                reply = _turn(graph, config, "user_message", message=question)
            assert reply["type"] == "text" and reply["message"] == answer["answer"]
            assert reply["data"]["pending_proposal"]["proposal_id"] == original_id
            assert "history" not in reply["data"]["pending_proposal"]
            assert _turn(graph, config, "accept_proposal", proposal_id="stale")["type"] == "error"
            assert (
                graph.get_state(config).values["pending_proposal"]
                == pending.values["pending_proposal"]
            )
            accepted = _turn(graph, config, "accept_proposal", proposal_id=original_id)
            assert accepted["data"]["version"] == 1 and "undo" in accepted["available_actions"]
            assert graph.get_state(config).values["pending_proposal"] is None
            assert graph.get_state(pending.config).values["recipe_history"]["current"] == 0
            completed = [c for c in graph.get_state_history(config) if not c.next]
            assert [c.values["event"] for c in completed[:4]] == [
                "accept_proposal",
                "accept_proposal",
                "user_message",
                "submit_ingredients",
            ]
            assert graph.get_state(other).values["phase"] == "discovery"


def test_checkpointed_clarification_can_resume_after_a_question():
    with catalog_snapshot() as catalog:
        graph = build_session_graph(catalog)
        config = initialise_session(graph)
        _turn(graph, config, "select_recipe", recipe_id=7281)
        item = graph.get_state(config).values["recipe_history"]
        message, clarification = clarification_turns[0]
        with patch(
            "ollama.Client.chat", return_value={"message": {"content": json.dumps(clarification)}}
        ):
            response = _turn(graph, config, "user_message", message=message)
        assert response["type"] == "clarification"
        pending = graph.get_state(config).values["pending_request"]
        assert pending and response["data"]["pending_question"] == pending["question"]
        question, answer = side_question
        with patch("ollama.Client.chat", return_value={"message": {"content": json.dumps(answer)}}):
            reply = _turn(graph, config, "user_message", message=question)
        assert reply["type"] == "text" and reply["data"]["pending_question"] == pending["question"]
        assert graph.get_state(config).values["pending_request"] == pending
        _turn(graph, config, "cancel")
        state = graph.get_state(config).values
        assert state["recipe_history"] == item and state["pending_request"] is None


def test_checkpointed_cooking_response_contract_and_restart():
    with TemporaryDirectory() as directory, catalog_snapshot() as catalog:
        path = Path(directory) / "sessions.sqlite"
        with open_session_graph(catalog, path) as graph:
            config = initialise_session(graph, "cook")
            _turn(graph, config, "select_recipe", recipe_id=7281)
            assert _turn(graph, config, "accept_recipe")["type"] == "numeric_input"
            assert _turn(graph, config, "set_servings", servings=-1)["type"] == "error"
            checklist = _turn(graph, config, "set_servings", servings=4)
            assert checklist["type"] == "ingredient_checklist" and checklist["data"]["ingredients"]
            assert "start_cooking" not in checklist["available_actions"]
            ref = {key: checklist["data"][key] for key in ("recipe_id", "version")}
            overview = _turn(graph, config, "confirm_checklist", **ref)
            assert overview["type"] == "preparation_overview" and overview["data"]["instructions"]
            assert "start_cooking" in overview["available_actions"]
            started = _turn(graph, config, "start_cooking", **ref)
            assert started["type"] == "cooking_tasks" and started["data"]["progress"] == 0
            first = started["data"]["current_step"]
            assert first in started["data"]["active_steps"]
            clock = datetime(2026, 1, 1, tzinfo=timezone.utc)
            _turn(graph, config, "start_timer", seconds=30, step_id=first, now=clock)
            paused = _turn(graph, config, "pause_cooking", now=clock + timedelta(seconds=10))
            assert "complete_step" not in paused["available_actions"]

        with open_session_graph(catalog, path) as graph:
            config = initialise_session(graph, "cook")
            resumed = _turn(graph, config, "resume_cooking", now=clock + timedelta(minutes=1))
            assert resumed["data"]["timers"][0]["remaining"] == 20
            with (
                replay_queries(),
                patch(
                    "src.agents.review.AgentTools._chat",
                    return_value=json.dumps(recovery_assessment),
                ),
            ):
                recovery = _turn(
                    graph, config, "problem", message="How do I prevent lumps in gravy?"
                )
            assert recovery["type"] == "recovery_proposal"
            assert "complete_step" not in recovery["available_actions"]
            result = _turn(
                graph, config, "reject_proposal", proposal_id=recovery["data"]["proposal_id"]
            )
            for _ in overview["data"]["instructions"]:
                assert result["type"] == "cooking_tasks"
                old = result["data"]["progress"]
                result = _turn(
                    graph, config, "complete_step", step_id=result["data"]["current_step"]
                )
                assert result["data"]["progress"] > old
            assert result["type"] == "completion" and result["data"]["progress"] == 100
            assert _turn(graph, config, "end_session")["available_actions"] == []


def test_contextual_cooking_advice_does_not_retrieve_or_propose_recovery():
    state = _cooking_state()
    initial = state["cooking_session"]
    cases = [
        (
            "How much oil should I add?",
            "quantity_guidance",
            "Use the amount in the ingredient list.",
        ),
        ("How do I know if it is cooked?", "doneness", "Look for a golden surface."),
        ("Why are we adding baking soda?", "ingredient_information", "It helps the batter rise."),
    ]
    for question, intent, answer in cases:
        with (
            patch(
                "src.agents.review.AgentTools._chat",
                return_value=json.dumps({"intent": intent, "answer": answer}),
            ) as model,
            patch("src.workflows.events.search", side_effect=AssertionError),
        ):
            state = cook(state, "user_message", message=question)
        model.assert_called_once()
        instructions, context, _ = model.call_args.args
        assert "experienced home cook" in instructions
        assert context["cooking"]["current_step"] == initial["current_step"]
        assert context["current_draft"]["instructions"][0]["step_id"] == initial["current_step"]
        assert context["version"] == initial["recipe_version"]
        assert state["response"]["type"] == "text" and state["response"]["message"] == answer
        assert (
            state["pending_proposal"] is None and state["cooking_session"]["completed_steps"] == []
        )
        assert state["cooking_session"]["modification_history"] == initial["modification_history"]
    assert context["recent_messages"][-1]["content"] == cases[-2][2]
    assert cook(state, "complete_step", step_id=initial["current_step"])["cooking_session"][
        "completed_steps"
    ]


def test_requested_retrieval_keeps_citations_in_metadata():
    from examples.review import _display, _sources

    verdict = {"intent": "technique", "needs_retrieval": True}
    cited = {"answer": "Look for small bubbles [1].", "source_numbers": [1]}
    with (
        catalog_snapshot() as catalog,
        replay_queries(),
        patch(
            "src.agents.review.AgentTools._chat",
            side_effect=[json.dumps(verdict), json.dumps(cited)],
        ),
    ):
        state = cook(
            _cooking_state(),
            "user_message",
            client=catalog.client,
            message="What does simmering mean?",
        )
    assert "[1]" not in _display(state)
    assert _sources(state)[0]["title"] == "Simmering / Overview"
    assert _sources(state)[0]["license"]
    assert state["response"]["data"]["sources"][0]["score"] is not None
