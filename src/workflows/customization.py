"""Graph for recipe questions, constraints, proposals and explicit review actions."""

import logging
from fractions import Fraction
from functools import cache
from uuid import uuid4

import httpx
import numpy as np
import ollama
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from cookmate_schema import StructuredRecipe
from src.agents.planner import conversation_context, review_consistency
from src.agents.review import (
    _APPROVAL_QUESTION,
    AgentTools,
    _route_review,
)
from src.config import settings
from src.ingestion.enrichment import serving_count
from src.retrieval.catalog import RecipeCatalog
from src.schemas.cooking import ADVICE_INTENTS, CHANGE_INTENTS
from src.schemas.events import (
    DISCOVERY,
    ENDED,
    FINAL,
    INGREDIENTS,
    REVIEW,
    SERVINGS,
    TIME,
)
from src.schemas.review import AgentDecision, AgentState, _ReviewReply
from src.schemas.search import RecipeSearchCriteria
from src.schemas.state import CookMateState, CustomState
from src.tools.amounts import _parse_amount
from src.tools.consistency import validate_consistency
from src.tools.history import export_history, restore_history
from src.tools.ingredients import _ingredient, _lookup, _mentions, _name_index
from src.tools.recipe_faq import generated_faqs, generated_reply, reviewed_source, similar_faq
from src.tools.summary import _recipe_key, get_recipe_summary
from src.tools.validation import check_restrictions, unsafe_change
from src.utils.text import _words
from src.workflows.discovery import cards, select_recipe_node
from src.workflows.events import require, validate_event
from src.workflows.review import execute_plan, request_clarification
from src.workflows.state import (
    commit_adaptation,
    confirmed_baseline,
    fits_draft,
    load_review,
    plan_adaptation,
    render_response,
)

logger = logging.getLogger(__name__)


def show(kind: str, message: str, data: dict | None = None, **changes) -> dict:
    return {
        "branch": "finish",
        "response": {"type": kind, "message": message, "data": data or {}},
        **changes,
    }


def draft(s: CookMateState) -> StructuredRecipe:
    return restore_history(s["recipe_history"]).draft_recipe


def missing_ids(recipe: StructuredRecipe, names: list[str]) -> list[int]:
    index = _name_index(recipe)
    return sorted(
        {
            recipe.ingredients[pos].ingredient_id
            for name in names
            for pos in _lookup(index, _words(name))
        }
    )


def edit_decision(operations: list[dict]) -> dict:
    return AgentDecision(
        intent="modify_recipe", operations=operations, requires_clarification=False
    ).model_dump(mode="json")


def interpret(s: CustomState) -> dict:
    event = s["event"]
    payload = s["payload"]
    if event == 'question':
        return {'branch': 'question'}
    if event in {"submit_ingredients", "submit_time"}:
        return {"branch": "constraints"}
    if event != "user_message":
        return {"branch": "control"}
    text = payload["message"]
    if s["phase"] == REVIEW and unsafe_change(text):
        return show(
            "text", "I can’t safely recommend that. Keep the safe method.", {"severity": "warning"}
        )
    review = load_review(s)
    review["user_input"] = text
    reply = _route_review(
        review, text, AgentTools(), context=conversation_context(s, review["draft_recipe"], text)
    )
    # Record the validated decision for inspection even when no edit is proposed.
    return {
        "decision": reply.decision.model_dump(mode="json"),
        **_route_reply(s, review, reply),
    }


def answer_question(s: CustomState, runtime: Runtime[RecipeCatalog]) -> dict:
    """Answer overview/preparation doubts without modifying the recipe or phase."""
    from src.retrieval.qdrant import search
    recipe = draft(s)
    entries = generated_faqs(runtime.context, s['recipe_history']['recipe_id'], recipe)
    exact = generated_reply(entries, s['payload']['message'])
    if exact and not s['preferences']:
        return show('text', exact['answer'], {'sources': exact['sources']})
    sources = []
    client = runtime.context.client
    try:
        if client is not None and client.collection_exists(settings.CULINARY_COLLECTION):
            hits = search(client, settings.CULINARY_COLLECTION, s['payload']['message'])
            sources = [{'number': i, **{key: hit.payload[key] for key in
                       ('key', 'title', 'text', 'source', 'credit', 'license')}}
                       for i, hit in enumerate(hits, 1)]
    except (ValueError, ConnectionError, httpx.HTTPError, ollama.ResponseError, RuntimeError):
        logger.debug("Cooking references unavailable for overview chat", exc_info=True)
    if stored := exact or similar_faq(entries, s['payload']['message']):
        sources = [{**source, 'number': i} for i, source in enumerate([*reviewed_source(stored), *sources], 1)]
    answer = AgentTools().cooking_guidance({
        'message': s['payload']['message'], 'phase': s['phase'],
        'recipe': recipe.model_dump(exclude={'metadata'}), 'current_step': None,
        'completed_steps': [], 'preferences': s['preferences'],
        'recent_messages': s['conversation_history'][-settings.RECENT_MESSAGES:], 'sources': sources,
    }, recovery=False)
    message = answer['answer']
    return show('text', message, {'sources': answer['sources']})


def _route_reply(s: CustomState, review: AgentState, reply: _ReviewReply) -> dict:
    decision = reply.decision
    if decision.intent in {"approval", "rejection"}:
        return show(
            "text",
            "Choose Accept or Reject to decide on the proposal."
            if s["pending_proposal"]
            else "There’s no change awaiting approval.",
        )
    if decision.intent in ADVICE_INTENTS or decision.intent == "ask_question":
        return show("text", reply.answer or "Could you rephrase that?")
    if s["phase"] == REVIEW and (
        decision.intent in CHANGE_INTENTS
        or (s["pending_proposal"] and decision.intent == "modify_recipe")
    ):
        return {"branch": "assess", "adaptation_request": s["payload"]["message"]}
    if s["pending_proposal"]:
        return show("text", "Accept or reject the current proposal first.")
    if s["phase"] != REVIEW:
        return show("text", "Please complete the form or go back to review.")
    if decision.intent == "clarify":
        if decision.clarification_question == _APPROVAL_QUESTION:
            return show("text", "Choose Accept recipe to select servings.")
        update = request_clarification(review, decision)
        return show("clarification", update["response"], pending_request=update["pending_request"])
    if decision.intent == "modify_recipe":
        if any(_needs_assessment(review["draft_recipe"], op) for op in decision.operations):
            return {"branch": "assess", "adaptation_request": s["payload"]["message"]}
        return {"branch": "preview"}
    if decision.intent == "recommend_another":
        return {"branch": "alternatives"}
    action = {"approve_recipe": "accept_recipe", "end_session": "end_session"}[decision.intent]
    validate_event(s, {"event": action})
    return {"branch": "control", "action": action}


def _needs_assessment(recipe: StructuredRecipe, op) -> bool:
    if op.operation in {"scale_servings", "set_time_limit"}:
        return False
    if op.operation == "adjust_quantity":
        ratio = Fraction(op.factor)
    elif op.operation == "update_ingredient_quantity":
        old = _parse_amount(_ingredient(recipe, op.ingredient).quantity)
        new = _parse_amount(op.quantity)
        if not old or not new:
            return True
        ratio = new[0][-1] / old[0][-1]
    else:
        return True
    return not Fraction(1, 2) <= ratio <= 2


def constraints(s: CustomState, runtime: Runtime[RecipeCatalog]) -> dict:
    catalog = runtime.context
    payload = s["payload"]
    recipe = draft(s)
    if s["event"] == "submit_time":
        minutes = payload["minutes"]
        changes = {"phase": REVIEW, "available_time_minutes": minutes}
        if fits_draft(s, catalog, minutes):
            return show("text", "The recipe fits your time budget.", **changes)
        return {
            "branch": "assess",
            "adaptation_request": f"Can we finish within {minutes} minutes?",
            **changes,
        }
    items = [
        ingredient
        for ingredient in recipe.ingredients
        if ingredient.ingredient_id in payload["ingredient_ids"]
    ]
    changes = {
        "phase": REVIEW,
        "missing_names": list(
            dict.fromkeys([*s.get("missing_names", []), *(item.name for item in items)])
        ),
        "missing_ingredient_ids": payload["ingredient_ids"],
    }
    return {
        "branch": "assess",
        "adaptation_request": "I don't have " + ", ".join(changes["missing_names"]),
        **changes,
    }


def assess(s: CustomState, runtime: Runtime[RecipeCatalog]) -> dict:
    """Use a no-inference path for explicit source omissions with no other constraints."""
    request = s["adaptation_request"]
    recipe = draft(s)
    items = [i for i in recipe.ingredients if i.name in s.get("missing_names", [])]
    named = _mentions(_name_index(recipe), recipe.recipe.name)
    if (
        s["event"] == "submit_ingredients"
        and items
        and all(i.optionality is True for i in items)
        and not any(recipe.ingredients[pos] in items for pos in named)
        and not s["preferences"]
        and s["available_time_minutes"] is None
    ):
        operations = [{"operation": "remove_ingredient", "ingredient": i.name} for i in items]
        return {"branch": "preview", "decision": edit_decision(operations)}
    result = plan_adaptation(s, runtime.context, request)
    outcome = (result.get("decision") or {}).get("recommended_action")
    if outcome == "suggest_alternative_recipe" or (
        s["event"] == "submit_time" and outcome == "decline_modification"
    ):
        return {**result, "branch": "alternatives"}
    return {**result, "branch": "finish"}


def alternatives(s: CustomState, runtime: Runtime[RecipeCatalog]) -> dict:
    catalog = runtime.context
    current_id = s["recipe_history"]["recipe_id"]
    criteria = s.get("search_criteria")
    original_criteria = RecipeSearchCriteria.model_validate(criteria) if criteria else None

    def compatible(rid, recipe):
        try:
            check_restrictions(
                recipe,
                {
                    **s["preferences"],
                    "verified_diets": catalog.verified.get(rid, {}).get("diets", []),
                },
            )
        except ValueError:
            return False
        return True

    ids = [
        recipe_id
        for recipe_id, recipe in catalog.recipes.items()
        if recipe_id != current_id
        and compatible(recipe_id, recipe)
        and catalog.fits_time(recipe_id, s["available_time_minutes"])
        and not missing_ids(recipe, s.get("missing_names", []))
        and (original_criteria is None or catalog.eligible(recipe_id, original_criteria))
    ]
    if current_id in catalog.vectors and all(rid in catalog.vectors for rid in ids):

        def similarity(recipe_id):
            a = catalog.vectors[current_id]
            b = catalog.vectors[recipe_id]
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

        ids.sort(key=similarity, reverse=True)
    rows = cards(ids[: settings.RECOMMENDATION_COUNT], catalog)
    message = "Choose another recipe." if rows else "No matching alternative found."
    if (s.get("decision") or {}).get("recommended_action"):
        message = s["decision"]["user_explanation"] + " " + message
    return show("recipe_cards", message, {"recipes": rows}, recommendations=rows)


def preview(s: CustomState, runtime: Runtime[RecipeCatalog]) -> dict:
    review = load_review(s)
    decision = AgentDecision.model_validate(s["decision"])
    notes = []
    for op in decision.operations:
        if op.operation == "scale_servings":
            return show("text", "Choose servings after accepting the recipe. No edits applied.")
        if op.operation == "set_time_limit":
            return show(
                "numeric_input", "How many minutes do you have?", {"field": "minutes"}, phase=TIME
            )
    try:
        trial = execute_plan(review, decision)
    except ValueError as exc:
        logger.debug("Proposed edit failed validation", exc_info=exc)
        return show("error", "I couldn’t apply those edits to this recipe. Try a smaller change.")
    if s["event"] == "submit_ingredients" and any(
        note.startswith("Review omission of ") and note not in draft(s).recipe.remarks
        for note in trial["draft_recipe"].recipe.remarks
    ):
        # A source flag alone cannot resolve a step that still uses the missing ingredient.
        return plan_adaptation(s, runtime.context, s["adaptation_request"])
    if trial["recipe_version"] == review["recipe_version"]:
        return show("text", "The draft already matches.", pending_request=None)
    try:
        revised = trial["draft_recipe"]
        concerns = validate_consistency(review["draft_recipe"], revised)
        checked = review_consistency(revised, concerns)
        check_restrictions(
            revised,
            {
                **s["preferences"],
                "unavailable_ingredients": [
                    *s["preferences"].get("unavailable_ingredients", []),
                    *s.get("missing_names", []),
                ],
            },
        )
    except ValueError as exc:
        logger.debug("Proposed edit failed consistency review", exc_info=exc)
        return show("error", "Those edits leave the recipe inconsistent. Try a smaller change.")
    public = {
        "proposal_id": uuid4().hex,
        "operations": trial["modification_plan"],
        "preview": {
            **get_recipe_summary(trial["draft_recipe"]),
            "instructions": [
                {"step_id": step.step_id, "action": step.action}
                for step in trial["draft_recipe"].instructions
            ],
        },
        "notes": notes,
        "consistency": {"status": "passed", "semantic_checks": checked},
    }
    proposal = {
        **public,
        "recipe_id": review["recipe_id"],
        "base_recipe_version": review["recipe_version"],
        "request": s["payload"].get("message") or s.get("adaptation_request", ""),
        "history": export_history(trial["recipe_history"]),
        "snapshot_key": _recipe_key(revised),
        "results": trial["tool_results"],
    }
    return show(
        "modification_proposal",
        "Would you like to apply these changes?\n" + trial["response"].partition("\n")[2],
        public,
        pending_request=None,
        pending_proposal=proposal,
    )


def control(s: CustomState, runtime: Runtime[RecipeCatalog]) -> dict:
    catalog = runtime.context
    event = s["action"]
    payload = s["payload"]
    if event == "select_cooking_method":
        history = restore_history(s["recipe_history"])
        require((payload["recipe_id"], payload["version"]) == (history.recipe_id, history.current_version),
                "The displayed recipe has changed.")
        methods = catalog.cooking_methods.get(history.recipe_id, [])
        method = next((item for item in methods if item.method_id == payload["method_id"]), None)
        require(method is not None, "That cooking method is unavailable.")
        if method == history.draft_recipe:
            return show("recipe_preview", "This method is selected.", get_recipe_summary(method))
        # Selecting a source method is a new draft version and invalidates preparation approval.
        check_restrictions(method, s["preferences"])
        history.save_draft(method, f"Select {method.method_name}")
        return show("recipe_preview", "Cooking method updated.", get_recipe_summary(method),
                    recipe_history=export_history(history), checklist_for=None, target_servings=None,
                    serving_baseline=None, recipe_enrichment=None, role_assessments={},
                    missing_ingredient_ids=missing_ids(method, s.get("missing_names", [])))
    if event == "missing_ingredients":
        items = draft(s).ingredients
        choices = {
            "options": [item.name for item in items],
            "ingredient_ids": [item.ingredient_id for item in items],
        }
        return show(
            "multi_select", "Which ingredients are unavailable?", choices, phase=INGREDIENTS
        )
    if event == "insufficient_time":
        return show(
            "numeric_input", "How many minutes do you have?", {"field": "minutes"}, phase=TIME
        )
    if event == "clear_constraints":
        preferences = {
            k: v
            for k, v in s["preferences"].items()
            if k not in {"unavailable_ingredients", "unavailable_equipment"}
        }
        return show(
            "text",
            "Constraints cleared.",
            preferences=preferences,
            missing_names=[],
            missing_ingredient_ids=[],
            available_time_minutes=None,
        )
    if event == "back_to_review" or (event == "cancel" and s["phase"] in {INGREDIENTS, TIME}):
        return show("recipe_preview", "Recipe details", get_recipe_summary(draft(s)), phase=REVIEW)
    if event == "confirm_serving_baseline":
        return show(
            "numeric_input",
            f"Starting yield confirmed as {payload['servings']} servings. How many would you like to make?",
            {"field": "servings", "min": 1},
            serving_baseline={**payload, "provenance": "user_confirmed"},
        )
    if event == "set_servings":
        history = restore_history(s["recipe_history"])
        edit = {"operation": "scale_servings", "target_servings": payload["servings"]}
        if serving_count(history.draft_recipe) is None:
            edit["base_servings"] = confirmed_baseline(s)
        operations = [edit]
        results = []
        history.apply_plan(
            {"modifications": operations, "requires_clarification": False}, tool_results=results
        )
        recipe = history.draft_recipe
        return show(
            "ingredient_checklist",
            "Review the final ingredients and equipment.",
            {
                **get_recipe_summary(recipe),
                "ingredients": [i.model_dump(mode="json") for i in recipe.ingredients],
                "equipment": [i.model_dump(mode="json") for i in recipe.equipment],
            },
            phase=FINAL,
            target_servings=payload["servings"],
            recipe_history=export_history(history),
            checklist_for=None,
            tool_results=results,
        )
    if event == "confirm_checklist":
        recipe = draft(s)
        return show(
            "preparation_overview",
            "Checklist confirmed. Ready to start cooking.",
            {
                **get_recipe_summary(recipe),
                "instructions": [step.model_dump(mode="json") for step in recipe.instructions],
                "cooking_conditions": [
                    c.model_dump(mode="json") for c in recipe.cooking_conditions
                ],
            },
            checklist_for=payload,
        )
    if event == "back_to_home":
        return show(
            "text",
            "Back to discovery.",
            phase=DISCOVERY,
            recipe_history=None,
            recipe_enrichment=None,
            serving_baseline=None,
            missing_names=[],
            missing_ingredient_ids=[],
            available_time_minutes=None,
        )
    if event == "end_session":
        return show(
            "text", "Session closed.", phase=ENDED, pending_request=None, pending_proposal=None
        )
    if event in {"reject_proposal", "cancel"}:
        return show("text", "Draft unchanged.", pending_request=None, pending_proposal=None)
    if event == "select_recipe":
        require(
            payload["recipe_id"] in {item["recipe_id"] for item in s["recommendations"]},
            "Select a displayed alternative.",
        )
        return {**select_recipe_node(s, runtime), "branch": "finish", "recommendations": []}
    if event == "accept_recipe":
        check_restrictions(draft(s), s["preferences"])
        require(not s["missing_ingredient_ids"], "Resolve missing ingredients first.")
        require(
            fits_draft(s, catalog, s["available_time_minutes"]),
            "Time limit unresolved.",
        )
        if serving_count(draft(s)) is None and not confirmed_baseline(s):
            return show(
                "numeric_input",
                "The recipe gives no serving count. Confirm the starting yield before scaling."
                if draft(s).recipe.servings is None
                else "The recipe gives an uncertain yield. Confirm a starting serving count before scaling.",
                {"field": "base_servings", "min": 1},
                phase=SERVINGS,
                checklist_for=None,
            )
        return show(
            "numeric_input",
            "How many servings?",
            {"field": "servings", "min": 1},
            phase=SERVINGS,
            checklist_for=None,
        )
    if event == "accept_proposal":
        proposal = s["pending_proposal"]
        if proposal.get("kind") == "adaptation":
            return {"branch": "finish", "recommendations": [], **commit_adaptation(s)}
        history = restore_history(proposal["history"])
        revised = history.draft_recipe
        validate_consistency(draft(s), revised)
        if proposal.get("snapshot_key") and _recipe_key(revised) != proposal["snapshot_key"]:
            raise ValueError(
                "This recipe differs from the preview. Review it again before approving."
            )
        check_restrictions(
            revised,
            {
                **s["preferences"],
                "unavailable_ingredients": [
                    *s["preferences"].get("unavailable_ingredients", []),
                    *s.get("missing_names", []),
                ],
            },
        )
        results = proposal["results"]
    elif event in {"undo", "redo"}:
        history = restore_history(s["recipe_history"])
        if event == "undo":
            history.undo()
        else:
            history.redo()
        results = []
    else:
        raise ValueError(f"Unsupported review event: {event}")
    return show(
        "recipe_preview",
        "Recipe updated.",
        get_recipe_summary(history.draft_recipe),
        recipe_history=export_history(history),
        pending_proposal=None,
        checklist_for=None,
        recommendations=[],
        tool_results=results,
        missing_ingredient_ids=missing_ids(history.draft_recipe, s.get("missing_names", [])),
    )


def finish(s: CustomState, runtime: Runtime[RecipeCatalog]) -> dict:
    response = render_response(s, runtime.context)
    if s["event"] == "select_recipe":
        return {"response": response}
    log = list(s["conversation_history"])
    chat = s['event'] in {'user_message', 'question'}
    if chat:
        log.append({"role": "user", "content": s["payload"]["message"], 'kind': 'chat'})
    log.append({"role": "assistant", "content": response["message"],
                'kind': 'chat' if chat else 'workflow', 'sources': response['data'].get('sources', [])})
    return {"conversation_history": log, "response": response}


@cache
def build_customization_graph() -> CompiledStateGraph:
    g = StateGraph(CustomState, context_schema=RecipeCatalog)
    nodes = {
        "interpret": interpret,
        "question": answer_question,
        "constraints": constraints,
        "assess": assess,
        "alternatives": alternatives,
        "preview": preview,
        "control": control,
        "finish": finish,
    }
    for name, function in nodes.items():
        g.add_node(name, function)
    g.add_edge(START, "interpret")
    for name in ("interpret", "constraints", "assess"):
        g.add_conditional_edges(name, lambda s: s["branch"])
    for name in ("alternatives", "preview", "control", "question"):
        g.add_edge(name, "finish")
    g.add_edge("finish", END)
    return g.compile(checkpointer=False)


def customize(s: CookMateState, event: str, *, catalog: RecipeCatalog, **payload) -> CustomState:
    """Run a review turn. Proposed versions remain private until acceptance."""
    require(
        s["phase"] in {REVIEW, INGREDIENTS, TIME}
        or (
            s["phase"] in {SERVINGS, FINAL}
            and event
            in {
                "set_servings",
                "confirm_serving_baseline",
                "confirm_checklist",
                "back_to_review",
                "cancel",
                "end_session",
                "question",
            }
        ),
        "Outside customization.",
    )
    e, _ = validate_event(s, {"event": event, "payload": payload})
    inputs = {
        **s,
        **e.model_dump(),
        "action": e.event,
        "decision": None,
        "response": None,
        "tool_results": [],
    }
    result = build_customization_graph().invoke(inputs, context=catalog)
    logger.debug("%s → %s → %s", event, result["phase"], result["response"]["message"])
    return result
