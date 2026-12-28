"""Validate phase transitions and orchestrate one cooking event at a time."""

import re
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

from src.agents.guidance import prepare_tips
from src.agents.planner import conversation_context
from src.agents.review import AgentTools, pan_hazard
from src.config import settings
from src.ingestion.enrichment import serving_count
from src.retrieval.catalog import RecipeCatalog
from src.retrieval.qdrant import open_client, search
from src.schemas.cooking import CHANGE_INTENTS, CookingSession, StartingAmount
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
from src.tools.amounts import _parse_amount
from src.tools.consistency import step_has_measure
from src.tools.history import export_history, restore_history
from src.tools.ingredients import _ingredient, get_affected_steps
from src.tools.scheduling import cooking_schedule
from src.tools.step_questions import CHECK_QUESTION, PREP_QUESTION, faq_reply, publisher_faqs
from src.tools.recipe_faq import generated_faqs, generated_reply, reviewed_source, similar_faq
from src.tools.validation import check_restrictions, unsafe_change
from src.utils.clock import _now
from src.workflows.state import (
    commit_adaptation,
    confirmed_baseline,
    conversational_message,
    plan_adaptation,
    render_response,
    blocking_request,
)


class EventError(ValueError):
    """A rejected action with a message intended for the cook."""


def _explicit_chat_request(message: str, quote: str | None) -> bool:
    if not quote or not quote.strip():
        return False
    request = quote.strip()
    # Require a whole request so fragments such as "change the recipe" taken
    # from "Would that change the recipe?" cannot supply consent.
    sentences = re.split(r"(?<=[.!?])\s+|\n+", message.strip())
    if request != message.strip() and request not in sentences:
        return False
    return not re.search(
        r"(?:^|[,:]\s*)(?:(?:can|could|should|may) (?:i|we)\b|"
        r"would (?!you\b)|(?:is|was) (?:it|that|this) (?:fine|ok(?:ay)?|safe)\b)",
        request, re.I,
    )


def require(condition: object, message: str) -> None:
    if not condition:
        raise EventError(message)


def check_cooking(s: CookMateState, name: str, p: dict) -> None:
    require(s["cooking_session"] is not None, "No cooking session.")
    c = sessions.restore_cooking_session(s["cooking_session"])
    h = s["recipe_history"]
    require(
        (c.recipe_id, c.recipe_version) == (h["recipe_id"], h["current"]),
        "The current recipe has changed. Open the cooking session again.",
    )
    require(
        h["approved"] == c.recipe_version
        and c.recipe_version < len(h["snapshots"])
        and h["snapshots"][c.recipe_version] == c.recipe_snapshot,
        "Confirm the current recipe before cooking.",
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
        require(p["step_id"] in c.available_next_steps + c.active_steps, "Step isn't ready.")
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
    pending = blocking_request(s) is not None or proposal is not None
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
    if name == "submit_feedback":
        require(not s.get("feedback"), "Feedback already received.")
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
    if name == "submit_ingredients":
        recipe = restore_history(h).draft_recipe
        valid = {item.ingredient_id for item in recipe.ingredients}
        require(set(p["ingredient_ids"]) <= valid, "Unknown ingredient ID.")
    if name in {"confirm_serving_baseline", "set_servings"}:
        recipe = restore_history(h).draft_recipe
        count = serving_count(recipe)
        if name == "confirm_serving_baseline":
            require(count is None, "This recipe already gives a starting serving count.")
            require(
                (p["recipe_id"], p["version"]) == (h["recipe_id"], h["current"]),
                "Review the current recipe before confirming its yield.",
            )
        else:
            require(
                count is not None or confirmed_baseline(s),
                "Confirm how many servings the original quantities make before scaling.",
            )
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


def _amount_advice(
    session: CookingSession, answer: str | None, estimate: StartingAmount | None
) -> tuple[str, dict]:
    """Ground a small starting estimate in the currently displayed, unfinished action."""
    if estimate is None:
        return answer or "Which part would you like help with?", {}
    cautious = (
        "I couldn’t verify a starting amount for this step. "
        "What size batch and equipment are you using?",
        {},
    )
    step = sessions.get_current_step(session)
    if (
        step is None
        or estimate.step_id != step.step_id
        or step.step_id not in session.active_steps
        or unsafe_change(f"{estimate.model_dump_json()} {answer or ''}")
        or re.search(
            r"\b(?:deep[- ]fr\w*|ferment\w*|canning|preserv\w*|pressure cook\w*)\b",
            step.action,
            re.I,
        )
        or re.search(r"\d+\s*(?:°|degrees?\b|minutes?\b|seconds?\b)", estimate.cue, re.I)
    ):
        return cautious
    try:
        ingredient = _ingredient(session.recipe, estimate.ingredient)
        amount = _parse_amount(estimate.quantity)
        existing = _parse_amount(ingredient.quantity)
    except ValueError:
        return cautious
    links = get_affected_steps(session.recipe, ingredient)
    cap = {"tsp": 12, "tbsp": 4, "mL": 60, "g": 60, "cup": 1 / 4}[estimate.unit]
    if (
        existing is not None
        or step.step_id not in links["direct_step_ids"]
        or step_has_measure(session.recipe, step, ingredient)
        or amount is None
        or amount[2]
        or amount[0][-1] > cap
    ):
        return cautious
    amount_text = (
        f"Estimated starting amount: {estimate.quantity} {estimate.unit} {ingredient.name}."
    )
    return " ".join(filter(None, [amount_text, estimate.cue, answer])), {
        "estimate": {
            **estimate.model_dump(mode="json"),
            "ingredient": ingredient.name,
            "provenance": "estimated",
        }
    }


def _schedule(s: CookingState, session: CookingSession, runtime: Runtime[CookingContext]) -> dict:
    return cooking_schedule(
        session,
        now=runtime.context.now if runtime.context else None,
        equipment=s.get("available_equipment"),
        unavailable=tuple(s["preferences"].get("unavailable_equipment", [])),
        pending=bool(s["pending_proposal"] or s["pending_request"]),
    )


def _cooking_event(s: CookingState, runtime: Runtime[CookingContext]) -> dict:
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
        active = " ".join(
            step.action
            for step in session.recipe.instructions
            if step.step_id in session.active_steps
        )
        warning = pan_hazard(event.payload["message"], active)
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
    decision = None
    if action in {"user_message", "question", "problem"} and unsafe_change(
        event.payload["message"]
    ):
        return {
            **update,
            "session": session,
            "route": "save_turn",
            **_reply(
                "text",
                "I can’t safely recommend that. Keep the safe method.",
                {"severity": "warning"},
            ),
        }
    if action in {"user_message", "question"} and re.fullmatch(
        r"(?:what (?:can|should|could) (?:i|we) (?:do|prepare) (?:while (?:i |we )?wait(?:ing)?|in the meantime)|while waiting|meanwhile)[?.! ]*",
        event.payload["message"],
        re.I,
    ):
        offer = _schedule(s, session, runtime).get("parallel")
        message = (
            "While you wait, you can do this nearby. " + offer["action"]
            if offer
            else "Stay with the current task. There’s no separate preparation to start right now."
        )
        return {
            **update,
            "session": session,
            "route": "save_turn",
            "decision": {"intent": "waiting"},
            **_reply("text", message),
        }
    if action in {"user_message", "question"}:
        message = event.payload["message"]
        catalog = runtime.context.catalog if runtime.context else None
        entries = generated_faqs(catalog, session.recipe_id, session.recipe)
        exact = generated_reply(entries, message)
        if exact and not s['preferences']:
            return {**update, 'session': session, 'route': 'save_turn',
                    **_reply('text', exact['answer'], {'sources': exact['sources']})}
        if reply := faq_reply(publisher_faqs(catalog, session.recipe_id), message):
            answer, sources = reply
            return {**update, "session": session, "route": "save_turn",
                    **_reply("text", answer, {"sources": sources})}
        if match := exact or similar_faq(entries, message):
            return {**update, 'session': session, 'route': _COOKING_ROUTES['question'],
                    'matched_faq': match, 'decision': {'intent': 'question'}}
        if message in {PREP_QUESTION, CHECK_QUESTION}:
            return {**update, "session": session, "route": _COOKING_ROUTES["question"],
                    "decision": {"intent": "question"}}
    if action == "user_message":
        message = event.payload["message"]
        context = conversation_context(s, session.recipe, message)
        context["schedule"] = _schedule(s, session, runtime)
        try:
            intent = AgentTools().cooking_intent(context)
        except ValueError:
            return {**update, "session": session, "route": _COOKING_ROUTES["question"]}
        decision = intent.model_dump(exclude={"answer", "estimate"})
        change = intent.intent in CHANGE_INTENTS
        recovery = intent.intent in {"problem", "recovery"}
        if change or recovery:
            explicit = _explicit_chat_request(message, intent.explicit_request)
            reviewing_edit = change and pending.get("kind") == "adaptation"
            actionable = (intent.answerable and explicit and (not pending or reviewing_edit)
                          and session.status == "in_progress"
                          and session.current_step in session.active_steps)
            if not actionable:
                return {**update, "session": session, "route": _COOKING_ROUTES["question"],
                        "decision": {"intent": "question"}}
        if not intent.answerable:
            message = intent.answer or 'I need more information to answer that reliably. Could you clarify the ingredient or step?'
            return {**update, 'session': session, 'route': 'save_turn', 'decision': decision,
                    **_reply('text', message)}
        if change:
            action = "adaptation"
        elif recovery:
            action = "problem"
        elif (
            intent.intent in {"approval", "rejection", "clarify"}
            or not intent.needs_retrieval
        ):
            answer = intent.answer
            if intent.intent in {"approval", "rejection"}:
                answer = (
                    "Choose Accept or Reject to decide on the proposal."
                    if pending
                    else "There’s no change awaiting approval."
                )
            if answer or intent.estimate:
                message, advice = _amount_advice(
                    session,
                    answer,
                    intent.estimate if intent.intent in {"question", "quantity_guidance"} else None,
                )
                return {
                    **update,
                    "session": session,
                    "route": "save_turn",
                    "decision": decision,
                    **_reply(
                        "clarification" if intent.intent == "clarify" else "text",
                        message,
                        advice,
                    ),
                }
            action = "question"
        else:
            action = "question"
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
        "decision": decision or {"intent": action},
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
    step = sessions.get_current_step(s["session"])
    return _reply("cooking_tasks", step.action, {"tasks": s["tasks"]})


def _finish_cooking(s: CookingState) -> dict:
    session = sessions.finish_session(s["session"])
    return _reply(
        "completion",
        f"Your {session.recipe.recipe.name or 'dish'} is ready. Enjoy! You can leave feedback if you like.",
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
    return _reply("cooking_tasks", step.action, step.model_dump(), session=session)


def _manage_timer(s: CookingState, runtime: Runtime[CookingContext]) -> dict:
    session = s["session"]
    now = _now(runtime.context.now if runtime.context else None)
    expired = []
    if s["event"] == "start_timer":
        timer = sessions.start_timer(session, **s["payload"], now=now)
        label = s["payload"].get("label", "timer")
        message = f"Started {label} for {timer.seconds:g} seconds."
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
            labels = [t.label for t in expired if t.label != f"Step {t.step_id}"]
            message = (
                "Time is up for " + ", ".join(labels) + "."
                if labels
                else "Time is up. Check your food."
            )
    data = {
        "timers": [
            {**t.model_dump(mode="json"), "remaining": t.remaining(now)}
            for t in session.active_timers
        ],
        "expired": [t.model_dump(mode="json") for t in expired],
    }
    return _reply("cooking_tasks", message, data, session=session)


def _retrieve_knowledge(s: CookingState, runtime: Runtime[CookingContext]) -> dict:
    if s["payload"]["message"] in {PREP_QUESTION, CHECK_QUESTION}:
        return {"sources": []}
    db = runtime.context.client if runtime.context else None
    catalog = runtime.context.catalog if runtime.context else None
    session = s['session']
    question = s['payload']['message']
    stored = s.get('matched_faq')
    if stored is None and s['event'] == 'question':
        entries = generated_faqs(catalog, session.recipe_id, session.recipe)
        stored = generated_reply(entries, question) or similar_faq(entries, question)
    reviewed = reviewed_source(stored) if stored else []
    try:
        with nullcontext(db) if db is not None else closing(open_client()) as client:
            hits = search(client, settings.CULINARY_COLLECTION, question) if client.collection_exists(settings.CULINARY_COLLECTION) else []
    except (ValueError, ConnectionError, httpx.HTTPError, ollama.ResponseError, RuntimeError):
        hits = []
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
    return {"sources": [{**source, 'number': i} for i, source in enumerate([*reviewed, *sources], 1)]}


def _guidance(s: CookingState, runtime: Runtime[CookingContext], *, recovery: bool,
              revision_feedback: str | None = None) -> dict:
    session = s["session"]
    recipe = session.recipe
    current = sessions.get_current_step(session)
    now = _now(runtime.context.now if runtime.context else None)
    turn = conversation_context(s, recipe, s["payload"]["message"])
    context = {
        "message": s["payload"]["message"],
        "recipe": recipe.recipe.model_dump(exclude_none=True),
        "ingredients": [item.model_dump(exclude_none=True) for item in recipe.ingredients],
        "equipment": [item.name for item in recipe.equipment],
        "current_step": current.model_dump() if current else None,
        "nearby_steps": turn["current_draft"]["instructions"],
        "schedule": _schedule(s, session, runtime),
        "recoveries": turn["recoveries"],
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
        "pending_proposal": turn["pending_proposal"],
        "pending_request": turn["pending_request"],
        "approved_changes": turn["approved_changes"],
        "advisory_enrichment": turn.get("advisory_enrichment", []),
        "recent_messages": session.conversation_history[-settings.RECENT_MESSAGES :],
        "sources": s["sources"],
    }
    if revision_feedback:
        context["revision_feedback"] = revision_feedback
    if current and context["message"] in {PREP_QUESTION, CHECK_QUESTION}:
        context["suggestion_focus"] = "mise_en_place" if context["message"] == PREP_QUESTION else "observable_cues"
        context["nearby_steps"] = [
            step for step in context["nearby_steps"] if step["step_id"] in session.completed_steps
        ]
        context["prerequisites"] = [
            {"completed": step.step_id in session.completed_steps, **step.model_dump(exclude_none=True)}
            for step in recipe.instructions if step.step_id in current.dependencies
        ]
        for key in ("schedule", "tasks", "advisory_enrichment"):
            context.pop(key)
    return AgentTools().cooking_guidance(context, recovery=recovery)


def _answer_question(s: CookingState, runtime: Runtime[CookingContext], *,
                     revision_feedback: str | None = None) -> dict:
    answer = _guidance(s, runtime, recovery=False, revision_feedback=revision_feedback)
    estimate = StartingAmount.model_validate(answer["estimate"]) if answer.get("estimate") else None
    message, advice = _amount_advice(s["session"], answer["answer"], estimate)
    return _reply("text", message, {"sources": answer["sources"], **advice})


def _evaluate_recovery(s: CookingState, runtime: Runtime[CookingContext]) -> dict:
    try:
        evidence = _retrieve_knowledge(s, runtime)
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError):
        evidence = {"sources": []}
    context = {**s, **evidence}
    try:
        assessment = _guidance(context, runtime, recovery=True)
    except (ValueError, ConnectionError, httpx.HTTPError, ollama.ResponseError):
        if s["event"] != "user_message":
            raise
        assessment = {"options": [], "reason": "I couldn’t validate a recovery for this step."}
    unsafe = unsafe_change(" ".join([*assessment["options"], assessment["reason"]])) or any(
        re.search(
            r"\b(?:unmix|uncook|unfry|undo the addition|remove (?:the )?(?:dissolved|mixed.in|already added))\b",
            option,
            re.I,
        )
        for option in assessment["options"]
    )
    if s["event"] == "user_message" and (unsafe or not assessment["options"] or assessment.get("uncertainty") != "low"):
        feedback = ("A safe recovery could not be validated. Do not suggest undoing physical work."
                    if unsafe else assessment["reason"])
        return {**_answer_question(context, runtime, revision_feedback=feedback), "route": "save_turn"}
    if unsafe:
        return _reply(
            "clarification",
            "What have you already added, and what can still be adjusted?",
            route="save_turn",
        )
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
    try:
        result = plan_adaptation(s, catalog, s["payload"]["message"])
    except (ValueError, ConnectionError, httpx.HTTPError, ollama.ResponseError):
        result = _reply("text", "I couldn’t validate a change to the remaining steps.")
    response = result["response"]
    if result.get("pending_proposal"):
        return {key: result[key] for key in ("pending_proposal", "pending_request", "response", "decision")}
    if response["data"].get("severity") == "warning":
        return {"response": response, "decision": result.get("decision")}
    # A failed preview must not change constraints or leave a request to resolve.
    feedback = response["message"]
    try:
        evidence = _retrieve_knowledge(s, runtime)
        reply = _answer_question({**s, **evidence}, runtime, revision_feedback=feedback)
    except (ValueError, ConnectionError, httpx.HTTPError, ollama.ResponseError):
        reply = _reply("text", feedback)
    return {**reply, "decision": result.get("decision", s["decision"])}


def _resolve_recovery(s: CookingState) -> dict:
    if (s["pending_proposal"] or s["pending_request"] or {}).get("kind") == "adaptation":
        if s["event"] == "accept_proposal":
            try:
                return commit_adaptation(s)
            except ValueError:
                return _reply("text", "That revision no longer fits this session. You can continue with your current steps.",
                              pending_proposal=None, pending_request=None)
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


def _save_turn(s: CookingState, runtime: Runtime[CookingContext]) -> dict:
    session = s["session"]
    if s["phase"] == COOK and s["event"] in {"start_cooking", "accept_proposal"}:
        prepare_tips(s, session)
    if "message" in s["payload"]:
        sessions.record_message(session, "user", s["payload"]["message"])
        session.conversation_history[-1]['kind'] = 'chat'
    sessions.record_message(session, "assistant", conversational_message(s["response"]["message"]))
    session.conversation_history[-1].update(
        kind='chat' if 'message' in s['payload'] else 'workflow',
        sources=s['response'].get('data', {}).get('sources', []))
    changes = {
        "conversation_history": session.conversation_history,
        "cooking_session": sessions.export_cooking_session(session),
    }
    changes["response"] = render_response(
        {**s, **changes}, now=runtime.context.now if runtime.context else None
    )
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
    inputs = {**state, "pending_request": blocking_request(state), "event": event, "payload": payload}
    try:
        return build_cooking_graph().invoke(inputs, context=CookingContext(client, now, catalog))
    except (ConnectionError, httpx.HTTPError, ollama.ResponseError):
        if event in {"user_message", "question", "problem"}:
            session = sessions.restore_cooking_session(inputs["cooking_session"])
            failed = {**inputs, "session": session, "decision": None, "tool_results": [],
                      **_reply("text", "Cooking help is unavailable right now. You can keep cooking or retry your question.")}
            return {**inputs, **_save_turn(failed, Runtime(context=CookingContext(client, now, catalog))),
                    "decision": None, "tool_results": []}
        failed = {
            **inputs,
            "decision": None,
            "tool_results": [],
            **_reply(
                "error",
                "Cooking guidance is unavailable. Check the configured model services and retry. Progress is unchanged.",
            ),
        }
        return {**failed, "response": render_response(failed)}
