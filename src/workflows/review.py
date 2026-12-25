"""Manage conversational review, pending edits and the approved cooking handoff."""

from copy import deepcopy

import httpx
import ollama
from pydantic import ValidationError

from cookmate_schema import StructuredRecipe
from src.agents.grounding import _merge_operations
from src.agents.review import (
    _APPROVAL_QUESTION,
    AgentTools,
    _command,
    _route_review,
    _simple_reply,
)
from src.schemas.review import AgentDecision, AgentState
from src.tools.history import RecipeHistory
from src.tools.ingredients import _ingredient
from src.tools.sessions import get_current_step, start_session
from src.tools.summary import _recipe_key, get_recipe_summary
from src.tools.validation import validate_modified_recipe
from src.utils.text import _key


def _summary(recipe: StructuredRecipe) -> str:
    details = get_recipe_summary(recipe)
    return "\n".join(
        [
            details["recipe_name"] or "Suggested recipe",
            "Ingredients — " + ", ".join(details["ingredients"]),
            f"Servings — {details['servings'] or 'Not stated'}",
            f"Difficulty — {details['difficulty'] or 'Not stated'}",
            f"Cooking time — {details['cooking_time'] or 'Not stated'}",
        ]
    )


def _sync_review(state: AgentState, history: RecipeHistory) -> None:
    """Refresh all views from the same history, including versions on abandoned branches."""
    state.update(
        recipe_history=history,
        recipe_id=history.recipe_id,
        recipe_version=history.current_version,
        original_recipe=history.original_recipe,
        draft_recipe=history.draft_recipe,
        approved_recipe=history.approved_recipe,
        recipe_versions=[history.recipe_at(v["version"]) for v in history.versions],
    )


def _record_tool(state, tool, **details):
    state["tool_results"].append(
        {
            "tool": tool,
            "recipe_id": state.get("recipe_id"),
            "version": state.get("recipe_version"),
            **deepcopy(details),
        }
    )


def _message(state, role, text):
    state["conversation_history"].append({"role": role, "content": text})


def _respond(state, text):
    state["response"] = text
    _message(state, "assistant", text)
    return text


def _change_summary(history, before, changes, warnings):
    lines = [f"Draft V{history.current_version}"]
    servings = changes.get("recipe", {}).get("servings")
    if servings:
        lines.append(f"Servings — {servings['before'] or 'not stated'} → {servings['after']}")

    def amount(item):
        if not item.quantity:
            return "not specified"
        if item.unit and not _key(item.quantity).endswith(_key(item.unit)):
            return f"{item.quantity} {item.unit}"
        return item.quantity

    old = {item.name: item for item in history.recipe_at(before).ingredients}
    new = {item.name: item for item in history.draft_recipe.ingredients}
    for name, delta in changes.get("ingredients", {}).items():
        if "before" in delta:
            lines.append(
                f"Removed {name}"
                if delta["after"] is None
                else f"Added {name} — {amount(new[name])}"
            )
        elif "quantity" in delta or "unit" in delta:
            lines.append(f"{name} — {amount(old[name])} → {amount(new[name])}")
    if "instructions" in changes:
        lines.append("Changed steps — " + ", ".join(map(str, changes["instructions"])))
    if history.current_version == before:
        lines.append("The draft already matches this request.")
    lines.extend(f"Review — {warning}" for warning in dict.fromkeys(warnings))
    return "\n".join(lines)


def _review_update(state, recipe, recipe_id, query):
    history = RecipeHistory(recipe, recipe_id=recipe_id)
    original = history.original_recipe
    report = validate_modified_recipe(original)
    if not report["valid"] or not original.instructions:
        raise ValueError("The recipe needs valid ingredients and instructions. Try another recipe.")
    seen = state.get("seen_recipe_ids", [])
    if history.recipe_id in seen:
        raise ValueError("That recipe has already been shown. Try a different recipe.")

    update = AgentState(
        status="reviewing",
        intent="recommend_another" if seen else "",
        decision=None,
        recommendation_query=query,
        seen_recipe_ids=[*seen, history.recipe_id],
        pending_request=None,
        modification_plan=[],
        tool_results=[],
        intermediate_recipes=[],
        cooking_session=None,
        conversation_history=list(state.get("conversation_history", [])),
    )
    _sync_review(update, history)
    _respond(update, _summary(original))
    return update


def recommend_recipe(
    state: AgentState, *, tools: AgentTools | None = None, query: str | None = None
) -> AgentState:
    """Select a recipe without changing the input state or any recipe in the pool."""
    if state.get("status") in {"approved", "ended"}:
        raise ValueError("This review is closed. Initialise a new state.")
    query = query or state.get("recommendation_query", "")
    tools = tools or AgentTools()
    recipe_id, recipe = tools.recommend(query, list(state.get("seen_recipe_ids", [])))
    return _review_update(state, recipe, recipe_id, query)


def begin_recipe_review(
    state: AgentState,
    recipe: StructuredRecipe | dict,
    *,
    recipe_id: int | str | None = None,
    query: str | None = None,
) -> str:
    """Start directly with a particular extracted recipe."""
    if state["status"] != "initialising":
        raise ValueError("Use a new agent state to begin another review.")
    recipe = StructuredRecipe.from_recipe(recipe)
    if recipe_id is None:
        recipe_id = _recipe_key(recipe)
    state.update(_review_update(state, recipe, recipe_id, query or recipe.recipe.name or ""))
    return state["response"]


def request_clarification(state: AgentState, decision: AgentDecision) -> AgentState:
    """Build a pending state update. No recipe version or conversation is changed here."""
    if decision.intent != "clarify" or not decision.clarification_question:
        raise ValueError("A pending request needs a clarification question.")
    prior = state.get("pending_request") or {}
    answers = deepcopy(prior.get("answers", []))
    if prior:
        answers.append({"question": prior["question"], "answer": state["user_input"]})
    edits = _merge_operations(
        prior.get("identified_operations", []), decision.model_dump(exclude_none=True)["operations"]
    )
    pending = {
        "original_request": prior.get("original_request", state["user_input"]),
        "identified_operations": edits,
        "constraints": list(dict.fromkeys(prior.get("constraints", []) + decision.constraints)),
        "question": decision.clarification_question,
        "answers": answers,
        "recipe_id": state.get("recipe_id"),
        "version": state.get("recipe_version"),
    }
    if decision._needs_base_servings:
        pending["needs_base_servings"] = True
    if decision._needs_final_amount:
        pending["needs_final_amount"] = decision._needs_final_amount
    return AgentState(
        pending_request=pending,
        status="awaiting_clarification",
        response=pending["question"],
        modification_plan=deepcopy(edits),
    )


def execute_plan(state: AgentState, decision: AgentDecision) -> AgentState:
    """Return a complete agent update, leaving the caller's draft and history untouched."""
    if state.get("status") in {"approved", "ended"}:
        raise ValueError("This review is closed.")
    if decision.requires_clarification:
        raise ValueError("Unresolved clarification.")
    if decision.intent != "modify_recipe" or not decision.operations:
        raise ValueError("No executable operations identified.")
    decision = AgentDecision.model_validate(decision.model_dump(warnings=False))
    draft = StructuredRecipe.from_recipe(state["draft_recipe"])
    history = state.get("recipe_history")
    if history is None:
        history = RecipeHistory(draft, recipe_id=state.get("recipe_id"))
    if (
        state.get("recipe_version", history.current_version) != history.current_version
        or history.draft_recipe != draft
    ):
        raise ValueError("The draft changed. Review the current version before editing.")
    pending = state.get("pending_request")
    if pending and (pending["recipe_id"], pending["version"]) != (
        history.recipe_id,
        history.current_version,
    ):
        raise ValueError("This request belongs to a different recipe or version.")

    candidate = deepcopy(history)
    previous = history.current_version
    old_events = len(history.modification_history)
    results = []
    draft = candidate.apply_plan(decision.as_plan(), tool_results=results)
    report = validate_modified_recipe(draft)
    if not report["valid"] or not draft.instructions:
        raise ValueError(" ".join(report["errors"]) or "The changes would remove all instructions.")

    changes = candidate.compare(previous, candidate.current_version)
    events = candidate.modification_history[old_events:]
    # Keep warnings about the final version and substitution notes from this batch.
    warnings = report["warnings"] + [note for event in events for note in event.get("notes", [])]
    text = _change_summary(candidate, previous, changes, warnings)
    # A reduction may cancel the effect of scaling and disappear from the net diff.
    for event in events:
        operation = event["operation"]
        if operation["operation"] == "adjust_quantity":
            item = _ingredient(candidate.recipe_at(event["version"]), operation["ingredient"])
            amount = " ".join(filter(None, [item.quantity, item.unit]))
            if item.name not in changes.get("ingredients", {}):
                text += f"\n{item.name} — {operation['factor']} of the scaled amount ({amount})"
    ordered = [{"operation": row["tool"], **row["arguments"]} for row in results]
    update = AgentState(
        status="reviewing",
        pending_request=None,
        intent=decision.intent,
        decision=decision,
        modification_plan=ordered,
        tool_results=results,
        response=text,
        intermediate_recipes=[candidate.recipe_at(row["version"]) for row in results],
    )
    _sync_review(update, candidate)
    return update


def _review_edit(state, decision):
    if decision.requires_clarification:
        state.update(request_clarification(state, decision))
    else:
        state.update(execute_plan(state, decision))
    return state["response"]


def _approve_review(state):
    candidate = deepcopy(state["recipe_history"])
    candidate.approve(expected_version=state["recipe_version"])
    cooking = start_session(
        candidate, session_id=state["session_id"], messages=state["conversation_history"]
    )
    text = f"Approved V{cooking.recipe_version}. Cooking mode.\nStep {cooking.current_step} — {get_current_step(cooking).action}"
    cooking.conversation_history.append({"role": "assistant", "content": text})
    _sync_review(state, candidate)
    state.update(status="approved", cooking_session=cooking, pending_request=None)
    _record_tool(state, "start_session", step=cooking.current_step)
    return text


def _review_control(state, command):
    """Local history controls stay outside the six language model intents."""
    pending = state["pending_request"]
    if command == "cancel":
        state.update(status="reviewing", pending_request=None, modification_plan=[])
        return (
            "Pending changes cancelled. The draft is unchanged."
            if pending
            else "No pending request."
        )
    if pending:
        return pending["question"] + " You can also cancel the pending request."
    history = state["recipe_history"]
    previous = history.current_version
    history.undo() if command == "undo" else history.redo()
    _sync_review(state, history)
    state["modification_plan"] = []
    changes = history.compare(previous, history.current_version)
    _record_tool(state, command, before=previous, changes=changes)
    return _change_summary(history, previous, changes, [])


def _dispatch_review(state, tools, reply):
    decision = reply.decision
    intent = decision.intent
    pending = state["pending_request"]
    if intent == "recommend_another":
        query = state["recommendation_query"]
        if _command(state["user_input"]) not in {"different recipe", "another recipe"}:
            query = state["user_input"]
        state.update(recommend_recipe(state, tools=tools, query=query))
        state.update(intent=intent, decision=decision)
        return state["response"]  # The recommendation node records its own assistant message.
    if intent == "end_session":
        state.update(status="ended", pending_request=None, modification_plan=[])
        text = "Recipe review closed."
    elif intent == "ask_question":
        text = reply.answer or "I couldn't answer that question. Could you rephrase it?"
        if pending:
            text += "\n\nStill pending — " + pending["question"]
    elif intent == "clarify" and decision.clarification_question == _APPROVAL_QUESTION:
        text = decision.clarification_question + " Enter 'approve' to confirm."
    elif intent in {"modify_recipe", "clarify"}:
        text = _review_edit(state, decision)
    elif intent == "approve_recipe":
        text = (
            pending["question"] + " You can also cancel the pending request."
            if pending
            else _approve_review(state)
        )
    return _respond(state, text)


def agent_turn(state: AgentState, message: str, *, tools: AgentTools | None = None) -> str:
    """Route once, then execute only what the validated decision allows."""
    if state["status"] in {"approved", "ended"}:
        raise ValueError(
            "This review is closed. Use the cooking session or initialise a new state."
        )
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Enter a non-empty message.")
    tools = tools or AgentTools()
    message = message.strip()
    command = _command(message)
    state.update(user_input=message, intent="", decision=None)
    try:
        if state["status"] == "initialising":
            _message(state, "user", message)
            if command in {"end", "end session", "close session"}:
                reply = _simple_reply("end_session")
            elif command in {
                "approve",
                "approve recipe",
                "start cooking",
                "undo",
                "redo",
                "cancel",
            }:
                return _respond(state, "Choose a recipe first.")
            else:
                state.update(recommend_recipe(state, tools=tools, query=message))
                return state["response"]
        elif command in {"cancel", "undo", "redo"}:
            _message(state, "user", message)
            return _respond(state, _review_control(state, command))
        else:
            try:
                reply = _route_review(state, message, tools)
            finally:
                _message(state, "user", message)
        state.update(intent=reply.decision.intent, decision=reply.decision)
        return _dispatch_review(state, tools, reply)
    except (
        ValueError,
        RuntimeError,
        ConnectionError,
        httpx.HTTPError,
        ollama.ResponseError,
    ) as exc:
        _record_tool(state, state["intent"] or "review", error=str(exc))
        if isinstance(exc, (ConnectionError, httpx.HTTPError, ollama.ResponseError)):
            text = "I couldn’t reach the recipe or model service. Check the connection and retry."
        elif isinstance(exc, ValidationError):
            text = "I couldn’t validate that result. Please rephrase the request."
        else:
            text = f"I couldn’t complete that request. {exc}"
        if state["status"] == "awaiting_clarification":
            text += "\nReply to the pending question or enter 'cancel'."
        elif state["status"] == "reviewing":
            text += "\nThe draft is unchanged."
    return _respond(state, text)
