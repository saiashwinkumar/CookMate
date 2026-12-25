"""Validate phase transitions and orchestrate one cooking event at a time."""

from contextlib import closing, nullcontext
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from uuid import uuid4

import httpx
import ollama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from qdrant_client import QdrantClient

from src.agents.planner import adaptation_requested
from src.agents.review import AgentTools, _read_only_message, pan_hazard
from src.config import settings
from src.retrieval.catalog import RecipeCatalog
from src.retrieval.qdrant import open_client, search
from src.schemas.events import (
    COOK,
    DONE,
    ENDED,
    INGREDIENTS,
    PREP,
    REVIEW,
    RULES,
    TIME,
    UserEvent,
)
from src.schemas.state import CookingState, CookMateState, SessionPhase
from src.tools import sessions
from src.tools.history import export_history, restore_history
from src.tools.validation import check_restrictions, unsafe_change
from src.utils.clock import _now
from src.workflows.state import commit_adaptation, plan_adaptation, render_response


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_cooking(s: CookMateState, name: str, p: dict) -> None:
    require(s["cooking_session"] is not None, "No cooking session.")
    c = sessions.restore_cooking_session(s["cooking_session"])
    h = s["recipe_history"]
    require(
        (c.recipe_id, c.recipe_version) == (h["recipe_id"], h["current"]),
        "Cooking session and recipe version differ.",
    )
    require(
        h["approved"] == c.recipe_version
        and c.recipe_version < len(h["snapshots"])
        and h["snapshots"][c.recipe_version] == c.recipe_snapshot,
        "Cooking requires the approved recipe snapshot.",
    )
    if name == "resume_cooking":
        require(c.status == "paused", "Cooking isn't paused.")
        return
    if name in {
        "user_message",
        "question",
        "check_timers",
        "cancel",
        "reject_proposal",
        "previous_step",
        "return_to_active",
        "show_instructions",
    }:
        return
    require(c.status == "in_progress", "Resume cooking first.")
    if name == "start_step":
        require(p["step_id"] in c.available_next_steps, "Step isn't ready.")
    if name in {"complete_step", "start_timer"}:
        require(p["step_id"] in c.active_steps, "Step isn't active.")
    if name == "finish_cooking":
        required = {step.step_id for step in c.recipe.instructions}
        require(set(c.completed_steps) == required, "There are unfinished steps.")


def validate_event(s: CookMateState, raw: dict) -> tuple[UserEvent, SessionPhase]:
    """Check the payload and transition without changing the session."""
    e = UserEvent.model_validate(raw)
    name = e.event
    p = e.payload
    phase = s["phase"]
    _, allowed, destination = RULES[name]
    require(phase in allowed, f"{name} is unavailable during {phase}.")
    if name == "end_session":
        return e, ENDED
    proposal = s["pending_proposal"]
    pending = s["pending_request"] is not None or proposal is not None
    if pending:
        require(
            name
            in {
                "user_message",
                "question",
                "check_timers",
                "cancel",
                "accept_proposal",
                "reject_proposal",
                "pause_cooking",
                "resume_cooking",
                "show_instructions",
            },
            "Resolve or cancel the pending request first.",
        )
    if name == "cancel":
        require(pending or phase in {INGREDIENTS, TIME}, "Nothing to cancel.")
    h = s["recipe_history"]
    if phase in PREP | {COOK}:
        require(h is not None, "Select a recipe first.")
    if name == "undo":
        require(h["current"] != 0, "Already at the original recipe.")
    if name == "redo":
        require(h["redo"], "Nothing to redo.")
    if name in {"accept_proposal", "reject_proposal"}:
        require(proposal and p["proposal_id"] == proposal["proposal_id"], "No matching proposal.")
        if name == "accept_proposal":
            require(
                (proposal["recipe_id"], proposal["base_recipe_version"])
                == (h["recipe_id"], h["current"]),
                "Stale proposal.",
            )
    if name in {"submit_ingredients", "convert_unit"}:
        recipe = restore_history(h).draft_recipe
        valid = {item.ingredient_id for item in recipe.ingredients}
        ids = p["ingredient_ids"] if name == "submit_ingredients" else [p["ingredient_id"]]
        require(set(ids) <= valid, "Unknown ingredient ID.")
    if name in {"confirm_checklist", "start_cooking"}:
        ref = {"recipe_id": h["recipe_id"], "version": h["current"]}
        require(p == ref, "The displayed recipe has changed.")
        require(s["target_servings"] is not None, "Choose servings first.")
        require(not s["missing_ingredient_ids"], "Resolve missing ingredients.")
        if name == "start_cooking":
            require(s["checklist_for"] == ref, "Confirm the current checklist first.")
    if phase == COOK:
        check_cooking(s, name, p)
    if name == "cancel" and phase in {INGREDIENTS, TIME}:
        return e, REVIEW
    return e, destination or phase


def permitted_events(phase: SessionPhase) -> list[str]:
    return [name for name, (_, allowed, _) in RULES.items() if phase in allowed]


@dataclass(frozen=True)
class CookingContext:
    """Per-turn dependencies that never enter a saved session."""

    client: QdrantClient | None = None
    now: datetime | None = None
    catalog: RecipeCatalog | None = None


def _reply(kind: str, message: str, data: dict | None = None, **changes) -> dict:
    return {"response": {"type": kind, "message": message, "data": data or {}}, **changes}


_COOKING_ROUTES = {
    "start_cooking": "calculate_available_steps",
    "start_step": "start_step",
    "complete_step": "record_completion",
    "previous_step": "view_earlier_instruction",
    "return_to_active": "return_to_active",
    "show_instructions": "show_instructions",
    "start_timer": "manage_timer",
    "check_timers": "manage_timer",
    "pause_cooking": "manage_timer",
    "resume_cooking": "manage_timer",
    "question": "retrieve_cooking_knowledge",
    "problem": "evaluate_recovery_options",
    "adaptation": "assess_adaptation",
    "accept_proposal": "resolve_recovery",
    "reject_proposal": "resolve_recovery",
    "cancel": "resolve_recovery",
    "finish_cooking": "finish_cooking",
    "end_session": "end_session",
}


def _cooking_event(s: CookingState) -> dict:
    require(s["phase"] == COOK or s["event"] == "start_cooking", "Outside cooking.")
    event, _ = validate_event(s, {"event": s["event"], "payload": s["payload"]})
    action = event.event
    update = {**event.model_dump(), "response": None, "tool_results": [], "decision": None}
    if action == "start_cooking":
        history = restore_history(s["recipe_history"])
        check_restrictions(history.draft_recipe, s["preferences"])
        history.approve(expected_version=event.payload["version"])
        session = sessions.start_session(
            history, session_id=s["session_id"], messages=s["conversation_history"]
        )
        update.update(phase=COOK, recipe_history=export_history(history))
    else:
        session = sessions.restore_cooking_session(s["cooking_session"])
    if action in {"user_message", "question", "problem"}:
        step = sessions.get_current_step(session)
        warning = pan_hazard(event.payload["message"], step.action if step else "")
        if warning:
            return {
                **update,
                "session": session,
                "route": "save_turn",
                **_reply(
                    "text",
                    warning,
                    {
                        "severity": "warning",
                        "source": "https://www.usfa.fema.gov/prevention/home-fires/prevent-fires/cooking/",
                    },
                ),
            }
    pending = s["pending_proposal"] or s["pending_request"] or {}
    if action in {"user_message", "question"}:
        message = event.payload["message"]
        if pending.get("kind") != "recovery" and (
            adaptation_requested(message)
            or unsafe_change(message)
            or (s["pending_request"] and not _read_only_message(message))
        ):
            action = "adaptation"
        elif action == "user_message":
            action = AgentTools().cooking_intent(message)
    if action == "adaptation":
        require(pending.get("kind") != "recovery", "Resolve the pending recovery first.")
    elif event.event == "user_message":
        # Apply the same phase and pending-proposal guards as explicit events.
        validate_event(s, {"event": action, "payload": event.payload})
    if action == "problem":
        require(session.current_step in session.active_steps, "Return to an active step first.")
    return {
        **update,
        "session": session,
        "route": _COOKING_ROUTES[action],
        "decision": {"intent": action},
    }


def _record_completion(s: CookingState) -> dict:
    sid = s["payload"]["step_id"]
    session = sessions.complete_step(s["session"], sid)
    return {"session": session, "tool_results": [{"tool": "complete_step", "step_id": sid}]}


def _calculate_available_steps(s: CookingState) -> dict:
    session = s["session"]
    # Session tools already refresh readiness after every change of physical progress.
    done = set(session.completed_steps) == {step.step_id for step in session.recipe.instructions}
    return {
        "tasks": sessions.cooking_tasks(session),
        "route": "finish_cooking" if done else "display_available_tasks",
    }


def _display_available_tasks(s: CookingState) -> dict:
    lines = [f"Step {t['step_id']} ({t['status']}) — {t['action']}" for t in s["tasks"]]
    return _reply("cooking_tasks", "\n".join(lines), {"tasks": s["tasks"]})


def _finish_cooking(s: CookingState) -> dict:
    session = sessions.finish_session(s["session"])
    return _reply(
        "completion",
        "All steps completed. Cooking is finished.",
        {"completed_steps": session.completed_steps, "progress": 100},
        phase=DONE,
        session=session,
    )


def _view_instruction(s: CookingState) -> dict:
    session = s["session"]
    if s["event"] == "show_instructions":
        steps = [step.model_dump(mode="json") for step in session.recipe.instructions]
        return _reply("cooking_tasks", "Recipe instructions", {"instructions": steps})
    if s["event"] == "previous_step":
        step = sessions.go_to_previous_step(session)
    else:
        step = sessions.return_to_active_step(session)
    require(step is not None, "No active step to display.")
    return _reply(
        "cooking_tasks", f"Step {step.step_id} — {step.action}", step.model_dump(), session=session
    )


def _manage_timer(s: CookingState, runtime: Runtime[CookingContext]) -> dict:
    session = s["session"]
    now = _now(runtime.context.now if runtime.context else None)
    expired = []
    if s["event"] == "start_timer":
        timer = sessions.start_timer(session, **s["payload"], now=now)
        message = f"Started {timer.label} for {timer.seconds:g} seconds."
    elif s["event"] == "pause_cooking":
        sessions.pause_session(session, now=now)
        message = "Cooking and timers paused."
    elif s["event"] == "resume_cooking":
        sessions.resume_session(session, now=now)
        message = "Cooking and timers resumed."
    else:
        expired = sessions.check_timers(session, now=now)
        message = "No timers expired."
        if expired:
            message = "Time is up for " + ", ".join(t.label for t in expired) + "."
    data = {
        "timers": [
            {**t.model_dump(mode="json"), "remaining": t.remaining(now)}
            for t in session.active_timers
        ],
        "expired": [t.model_dump(mode="json") for t in expired],
    }
    return _reply("cooking_tasks", message, data, session=session)


def _retrieve_knowledge(s: CookingState, runtime: Runtime[CookingContext]) -> dict:
    db = runtime.context.client if runtime.context else None
    with nullcontext(db) if db is not None else closing(open_client()) as client:
        hits = search(client, settings.CULINARY_COLLECTION, s["payload"]["message"])
    sources = [
        {
            "number": i,
            "score": float(hit.score),
            **{
                key: hit.payload[key]
                for key in ("key", "title", "text", "source", "credit", "license")
            },
        }
        for i, hit in enumerate(hits, 1)
    ]
    return {"sources": sources}


def _guidance(s: CookingState, runtime: Runtime[CookingContext], *, recovery: bool) -> dict:
    session = s["session"]
    recipe = session.recipe
    current = sessions.get_current_step(session)
    now = _now(runtime.context.now if runtime.context else None)
    context = {
        "message": s["payload"]["message"],
        "recipe": recipe.recipe.model_dump(exclude_none=True),
        "ingredients": [item.model_dump(exclude_none=True) for item in recipe.ingredients],
        "equipment": [item.name for item in recipe.equipment],
        "current_step": current.model_dump() if current else None,
        "conditions": [
            c.model_dump(exclude_none=True)
            for c in recipe.cooking_conditions
            if c.step_id in {None, session.current_step}
        ],
        "completed_steps": session.completed_steps,
        "tasks": sessions.cooking_tasks(session),
        "timers": [
            {"step_id": t.step_id, "label": t.label, "remaining": t.remaining(now)}
            for t in session.active_timers
        ],
        "consumed": session.ingredients_consumed,
        "preferences": s["preferences"],
        "pending_recovery": s["pending_proposal"],
        "recent_messages": session.conversation_history[-settings.RECENT_MESSAGES :],
        "sources": s["sources"],
    }
    return AgentTools().cooking_guidance(context, recovery=recovery)


def _answer_question(s: CookingState, runtime: Runtime[CookingContext]) -> dict:
    answer = _guidance(s, runtime, recovery=False)
    return _reply("text", answer["answer"], {"sources": answer["sources"]})


def _evaluate_recovery(s: CookingState, runtime: Runtime[CookingContext]) -> dict:
    evidence = _retrieve_knowledge(s, runtime)
    assessment = _guidance({**s, **evidence}, runtime, recovery=True)
    if not assessment["options"]:
        return _reply("clarification", assessment["reason"], route="save_turn")
    return {"assessment": assessment, "route": "prepare_recovery_proposal"}


def _prepare_recovery(s: CookingState) -> dict:
    session = s["session"]
    assessment = s["assessment"]
    proposal = {
        "kind": "recovery",
        "proposal_id": uuid4().hex,
        "session_id": session.session_id,
        "recipe_id": session.recipe_id,
        "base_recipe_version": session.recipe_version,
        "step_id": session.current_step,
        "problem": s["payload"]["message"],
        "instruction": assessment["options"][0],
        "alternatives": assessment["options"][1:],
        "reason": assessment["reason"],
        "sources": assessment["sources"],
    }
    return {"pending_proposal": proposal}


def _request_approval(s: CookingState) -> dict:
    proposal = s["pending_proposal"]
    message = (
        f"Suggested recovery for step {proposal['step_id']} — {proposal['instruction']}\n"
        f"{proposal['reason']}\nDo you approve this recovery?"
    )
    return _reply("recovery_proposal", message, proposal.copy())


def _assess_adaptation(s: CookingState, runtime: Runtime[CookingContext]) -> dict:
    context = runtime.context or CookingContext()
    catalog = context.catalog or RecipeCatalog(recipes={}, client=context.client)
    return plan_adaptation(s, catalog, s["payload"]["message"])


def _resolve_recovery(s: CookingState) -> dict:
    if (s["pending_proposal"] or s["pending_request"] or {}).get("kind") == "adaptation":
        if s["event"] == "accept_proposal":
            return commit_adaptation(s)
        return _reply(
            "cooking_tasks", "Recipe unchanged.", pending_proposal=None, pending_request=None
        )
    if s["event"] != "accept_proposal":
        return _reply(
            "cooking_tasks",
            "Recovery dismissed. Continue the current step.",
            pending_proposal=None,
            pending_request=None,
        )
    session = s["session"]
    proposal = s["pending_proposal"]
    sessions.approve_recovery(session, proposal)
    return _reply(
        "cooking_tasks",
        f"Approved for step {proposal['step_id']} — {proposal['instruction']}",
        {"accepted_recovery": proposal.copy()},
        pending_proposal=None,
        session=session,
    )


def _save_turn(s: CookingState) -> dict:
    session = s["session"]
    if "message" in s["payload"]:
        sessions.record_message(session, "user", s["payload"]["message"])
    sessions.record_message(session, "assistant", s["response"]["message"])
    changes = {
        "conversation_history": session.conversation_history,
        "cooking_session": sessions.export_cooking_session(session),
    }
    changes["response"] = render_response({**s, **changes})
    return changes


@cache
def build_cooking_graph() -> CompiledStateGraph:
    """Compile the cooking event router. Each invocation ends at a user decision."""
    graph = StateGraph(
        CookingState,
        input_schema=CookMateState,
        output_schema=CookMateState,
        context_schema=CookingContext,
    )
    nodes = {
        "cooking_event": _cooking_event,
        "record_completion": _record_completion,
        "calculate_available_steps": _calculate_available_steps,
        "display_available_tasks": _display_available_tasks,
        "finish_cooking": _finish_cooking,
        "start_step": lambda s: {
            "session": sessions.start_step(s["session"], s["payload"]["step_id"])
        },
        "view_earlier_instruction": _view_instruction,
        "return_to_active": _view_instruction,
        "show_instructions": _view_instruction,
        "manage_timer": _manage_timer,
        "retrieve_cooking_knowledge": _retrieve_knowledge,
        "answer_using_current_context": _answer_question,
        "evaluate_recovery_options": _evaluate_recovery,
        "assess_adaptation": _assess_adaptation,
        "prepare_recovery_proposal": _prepare_recovery,
        "request_user_approval": _request_approval,
        "resolve_recovery": _resolve_recovery,
        "end_session": lambda s: _reply(
            "text", "Session closed.", phase=ENDED, pending_request=None, pending_proposal=None
        ),
        "save_turn": _save_turn,
    }
    for name, fn in nodes.items():
        graph.add_node(name, fn)
    graph.add_edge(START, "cooking_event")
    graph.add_conditional_edges(
        "cooking_event", lambda s: s["route"], sorted({*_COOKING_ROUTES.values(), "save_turn"})
    )
    for node in ("record_completion", "start_step"):
        graph.add_edge(node, "calculate_available_steps")
    graph.add_conditional_edges(
        "calculate_available_steps",
        lambda s: s["route"],
        ["finish_cooking", "display_available_tasks"],
    )
    graph.add_edge("retrieve_cooking_knowledge", "answer_using_current_context")
    graph.add_conditional_edges(
        "evaluate_recovery_options",
        lambda s: s["route"],
        ["prepare_recovery_proposal", "save_turn"],
    )
    graph.add_edge("prepare_recovery_proposal", "request_user_approval")
    for node in (
        "display_available_tasks",
        "finish_cooking",
        "view_earlier_instruction",
        "return_to_active",
        "show_instructions",
        "manage_timer",
        "answer_using_current_context",
        "request_user_approval",
        "resolve_recovery",
        "assess_adaptation",
        "end_session",
    ):
        graph.add_edge(node, "save_turn")
    graph.add_edge("save_turn", END)
    return graph.compile(checkpointer=False)


def cook(
    state: CookMateState,
    event: str,
    *,
    client: QdrantClient | None = None,
    catalog: RecipeCatalog | None = None,
    now: datetime | None = None,
    **payload,
) -> CookMateState:
    """Run one validated turn. Keep the returned state for the next cooking event."""
    inputs = {**state, "event": event, "payload": payload}
    try:
        return build_cooking_graph().invoke(inputs, context=CookingContext(client, now, catalog))
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError):
        failed = {
            **inputs,
            "decision": None,
            "tool_results": [],
            **_reply(
                "error",
                "Cooking guidance is unavailable. Check Ollama and retry. Progress is unchanged.",
            ),
        }
        return {**failed, "response": render_response(failed)}
