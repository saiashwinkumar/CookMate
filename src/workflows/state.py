"""Shared review and cooking state, approval transitions and public display responses."""

import re
from copy import deepcopy
from uuid import uuid4

from src.agents.planner import assess_adaptation, correct_step
from src.agents.review import pan_hazard
from src.retrieval.catalog import RecipeCatalog
from src.schemas.events import (
    COOK,
    DISCOVERY,
    DONE,
    ENDED,
    FINAL,
    INGREDIENTS,
    REVIEW,
    RULES,
    SERVINGS,
    TIME,
    GraphResponse,
)
from src.schemas.modifications import AdaptationDecision
from src.schemas.review import AgentState, initialise_agent_state
from src.schemas.state import CookMateState, initialise_cookmate_state
from src.tools.edits import StaleIngredientReference, adapt_recipe, scheduled_minutes
from src.tools.history import export_history, restore_history
from src.tools.ingredients import _ingredient, _mentions, _name_index
from src.tools.sessions import (
    cooking_tasks,
    export_cooking_session,
    restore_cooking_session,
    revise_session,
)
from src.tools.summary import get_recipe_summary
from src.tools.validation import _contains, unsafe_change, validate_adaptation
from src.workflows.review import _sync_review


def load_review(s: CookMateState) -> AgentState:
    if s["phase"] in {"cooking", "completed", "ended"}:
        raise ValueError("Recipe review is closed for this session.")
    review = initialise_agent_state()
    review.update(
        session_id=s["session_id"],
        recommendation_query=s["recommendation_query"],
        seen_recipe_ids=list(s["seen_recipe_ids"]),
        conversation_history=deepcopy(s["conversation_history"]),
        pending_request=deepcopy(s["pending_request"]),
    )
    if s["recipe_history"] is not None:
        history = restore_history(s["recipe_history"])
        _sync_review(review, history)
        review["status"] = "awaiting_clarification" if s["pending_request"] else "reviewing"
    return review


def review_update(review: AgentState) -> dict:
    decision = review.get("decision")
    return {
        "decision": (decision.model_dump(mode="json") if decision else None),
        "recipe_history": export_history(review["recipe_history"]),
        "recommendation_query": review["recommendation_query"],
        "seen_recipe_ids": list(review["seen_recipe_ids"]),
        "conversation_history": deepcopy(review["conversation_history"]),
        "pending_request": deepcopy(review["pending_request"]),
        "tool_results": deepcopy(review["tool_results"]),
    }


def cooking_state(review: AgentState) -> CookMateState:
    """Continue the exact approved conversation in the cooking graph."""
    session = review["cooking_session"]
    if review["status"] != "approved" or session is None:
        raise ValueError("Approve the recipe before entering the cooking graph.")
    state = initialise_cookmate_state(review["session_id"])
    state.update(
        review_update(review), phase="cooking", cooking_session=export_cooking_session(session)
    )
    state.update(
        event="start_cooking",
        payload={"recipe_id": session.recipe_id, "version": session.recipe_version},
        response={"type": "cooking_tasks", "message": review["response"] or "Ready to cook."},
    )
    state["response"] = render_response(state)
    return state


def _cooking_actions(s: CookMateState) -> list[str]:
    session = s["cooking_session"]
    running = session["status"] == "in_progress"
    actions = []
    if s["pending_request"]:
        actions.append("cancel")
    elif s["pending_proposal"]:
        if running:
            actions.append("accept_proposal")
        actions.extend(["reject_proposal", "cancel"])
    else:
        if running:
            if session["active_steps"]:
                actions.append("complete_step")
            if session["available_next_steps"]:
                actions.append("start_step")
            if session["active_steps"]:
                actions.append("start_timer")
            if not session["active_steps"] and not session["available_next_steps"]:
                actions.append("finish_cooking")
        completed = session["completed_steps"]
        if completed and session["current_step"] != completed[0]:
            actions.append("previous_step")
        if session["current_step"] in completed and session["active_steps"]:
            actions.append("return_to_active")
    actions.extend(["user_message", "show_instructions"])
    if session["active_timers"]:
        actions.append("check_timers")
    actions.append("pause_cooking" if running else "resume_cooking")
    return actions


def fits_draft(s: CookMateState, catalog: RecipeCatalog | None, minutes: int | None) -> bool:
    """Check a revised schedule before falling back to verified catalog time."""
    if minutes is None:
        return True
    history = s["recipe_history"]
    if history["current"]:
        revised = restore_history(history).draft_recipe
        elapsed = scheduled_minutes(revised)
        if elapsed is not None:
            return elapsed <= minutes
        if (
            revised.recipe.cooking_time is None
            and catalog
            and history["recipe_id"] in catalog.recipes
        ):
            if catalog.recipes[history["recipe_id"]].recipe.cooking_time:
                return False
    return bool(catalog and catalog.fits_time(history["recipe_id"], minutes))


def available_actions(s: CookMateState, catalog: RecipeCatalog | None = None) -> list[str]:
    """Offer controls that the current phase and outstanding decisions can handle."""
    phase = s["phase"]
    if phase == ENDED:
        return []
    if phase == DONE:
        return ["end_session"]
    if phase == COOK:
        return _cooking_actions(s)
    if s["pending_proposal"]:
        return ["accept_proposal", "reject_proposal", "user_message", "cancel"]
    if s["pending_request"]:
        return ["user_message", "cancel"]
    if phase == DISCOVERY:
        if s["recommendations"]:
            return ["select_recipe", "search_recipes"]
        return ["load_home", "browse_recipes", "search_recipes"]
    if phase == INGREDIENTS:
        return ["submit_ingredients", "cancel"]
    if phase == TIME:
        return ["submit_time", "cancel"]
    if phase == SERVINGS:
        return ["set_servings", "back_to_review", "user_message"]
    history = s["recipe_history"]
    if phase == FINAL:
        ref = {"recipe_id": history["recipe_id"], "version": history["current"]}
        primary = "start_cooking" if s["checklist_for"] == ref else "confirm_checklist"
        return [primary, "set_servings", "back_to_review", "user_message"]
    if phase == REVIEW:
        actions = []
        minutes = s["available_time_minutes"]
        time_ok = fits_draft(s, catalog, minutes)
        if not s["missing_ingredient_ids"] and time_ok:
            actions.append("accept_recipe")
        if s["recommendations"] and s["response"]["type"] == "recipe_cards":
            actions.append("select_recipe")
        if (
            s["missing_ingredient_ids"]
            or minutes is not None
            or s["preferences"].get("unavailable_equipment")
        ):
            actions.append("clear_constraints")
        if history["current"]:
            actions.append("undo")
        if history["redo"]:
            actions.append("redo")
        return [
            *actions,
            "missing_ingredients",
            "insufficient_time",
            "user_message",
            "back_to_home",
        ]
    raise ValueError(f"Unknown session phase {phase!r}.")


def render_response(s: CookMateState, catalog: RecipeCatalog | None = None) -> dict:
    """Render the post-turn state without leaking draft history or model internals."""
    reply = s["response"]
    data = dict(reply.get("data") or {})
    if reply["type"] == "cooking_tasks":
        session = s.get("session") or restore_cooking_session(s["cooking_session"])
        data.update(
            current_step=session.current_step,
            active_steps=session.active_steps,
            available_steps=session.available_next_steps,
            completed_steps=session.completed_steps,
            progress=round(
                100 * len(session.completed_steps) / len(session.recipe.instructions), 2
            ),
            status=session.status,
        )
        if "tasks" not in data:
            data["tasks"] = cooking_tasks(session)
    history = s["recipe_history"]
    if history and reply["type"] in {
        "recipe_preview",
        "ingredient_checklist",
        "preparation_overview",
    }:
        data.update(recipe_id=history["recipe_id"], version=history["current"])
    proposal = s["pending_proposal"]
    if proposal and reply["type"] not in {"modification_proposal", "recovery_proposal"}:
        public_keys = (
            "proposal_id",
            "operations",
            "preview",
            "notes",
            "step_id",
            "instruction",
            "alternatives",
            "reason",
            "sources",
            "adaptation",
            "summary",
        )
        data["pending_proposal"] = {key: proposal[key] for key in public_keys if key in proposal}
    if s["pending_request"]:
        data["pending_question"] = s["pending_request"]["question"]
    actions = available_actions(s, catalog)
    if any(s["phase"] not in RULES[action][1] for action in actions):
        raise ValueError("Response contains an action outside the current phase.")
    return GraphResponse(
        type=reply["type"], message=reply["message"], data=data, available_actions=actions
    ).model_dump(mode="json")


def _constraints(s: CookMateState, recipe, message: str) -> dict:
    """Accumulate explicit user restrictions independently of the planner's response."""
    preferences = deepcopy(s["preferences"])
    missing = list(s.get("missing_names", []))
    index = _name_index(recipe)
    text = message.casefold().replace("’", "'")
    for match in re.finditer(
        r"\b(allergic to|allergy to|avoid|can't eat|don't have|do not have|have no|out of|missing|can't use)\s+([^.!?;\n]+)",
        text,
    ):
        reason, words = match.groups()
        words = re.split(r"\b(?:for|instead|but|so|either|in this|can i|could i)\b", words)[0]
        if reason.startswith("allerg") or reason in {"avoid", "can't eat"}:
            key = "allergies" if reason.startswith("allerg") else "excluded_ingredients"
            names = [n.strip() for n in re.split(r",| and | or ", words) if n.strip()]
            preferences[key] = list(dict.fromkeys(preferences.get(key, []) + names))
        else:
            missing.extend(recipe.ingredients[i].name for i in sorted(_mentions(index, words)))
            unavailable = [item.name for item in recipe.equipment if _contains(words, item.name)]
            if unavailable:
                preferences["unavailable_equipment"] = list(
                    dict.fromkeys([*preferences.get("unavailable_equipment", []), *unavailable])
                )
    for key, pattern in (
        ("available_ingredients", r"\bi (?:only )?have ([^.!?;\n]+)"),
        ("dietary_preferences", r"\b(vegan|vegetarian|gluten.free|dairy.free|halal|kosher)\b"),
    ):
        for value in re.findall(pattern, text):
            preferences[key] = list(dict.fromkeys(preferences.get(key, []) + [value]))
    missing = list(dict.fromkeys(missing))
    return {
        "preferences": preferences,
        "missing_names": missing,
        "missing_ingredient_ids": [
            i.ingredient_id for i in recipe.ingredients if i.name in missing and i.ingredient_id
        ],
    }


def _stage_revision(state, plan, request, evidence):
    """Run the same checks on a private preview and again against the approval checkpoint."""
    history = restore_history(state["recipe_history"])
    before = history.draft_recipe
    candidate = adapt_recipe(before, plan)
    prefs = dict(
        state["preferences"],
        unavailable_ingredients=list(
            dict.fromkeys(
                [
                    *state["preferences"].get("unavailable_ingredients", []),
                    *state.get("missing_names", []),
                ]
            )
        ),
    )
    validate_adaptation(
        before,
        candidate,
        plan,
        request=request,
        evidence=evidence,
        preferences=prefs,
        equipment=state["available_equipment"],
    )
    budget = state.get("available_time_minutes")
    if budget is not None and (scheduled_minutes(candidate) or 0) > budget:
        raise ValueError("The revised schedule exceeds your time limit.")
    history.save_draft(candidate, plan.user_explanation)
    session = None
    if state["phase"] == COOK:
        history.approve(expected_version=history.current_version)
        session = revise_session(restore_cooking_session(state["cooking_session"]), history)
    return history, session


def plan_adaptation(s: CookMateState, catalog: RecipeCatalog, message: str) -> dict:
    """Assess one complete request for both review and active cooking."""
    recipe = restore_history(s["recipe_history"]).draft_recipe
    pending = s["pending_proposal"] or s["pending_request"] or {}
    prior = pending.get("request", pending.get("original_request", ""))
    request = f"{prior}\n{message}".strip()
    constraints = _constraints(s, recipe, message)
    state = {**s, **constraints}
    base = {"pending_proposal": None, "pending_request": None, **constraints}

    def reply(kind, explanation, data=None, **updates):
        return {
            **base,
            **updates,
            "response": {"type": kind, "message": explanation, "data": data or {}},
        }

    warning = pan_hazard(message, "")
    if warning or unsafe_change(request):
        return reply(
            "text",
            warning or "I can’t safely recommend this change. Keep the safe method.",
            {"severity": "warning"},
            decision={"intent": "decline_modification"},
        )
    h = state["recipe_history"]

    def clarify(question, explanation=""):
        prompt = {
            "kind": "adaptation",
            "original_request": request,
            "question": question,
            "identified_operations": [],
            "constraints": [],
            "answers": [],
            "recipe_id": h["recipe_id"],
            "version": h["current"],
        }
        return reply("clarification", explanation or question, pending_request=prompt)

    plan = None
    try:
        plan, evidence = assess_adaptation(state, recipe, request, catalog)
        decision = plan.model_dump(mode="json", exclude_none=True)
        decision["instruction_changes"] = [
            r.model_dump(mode="json") for r in plan.instruction_changes
        ]
        decision["evidence_basis"] = "retrieved" if evidence else "general_culinary_knowledge"
        base["decision"] = decision
        base["role_assessments"] = {
            "version": h["current"],
            "roles": [
                c.model_dump(include={"ingredient", "primary_role", "functional_roles"})
                for c in plan.changes
            ],
        }
        if unsafe_change(plan.model_dump_json()):
            return reply("text", "I can’t verify a safe way to do that.", {"severity": "warning"})
        if plan.recommended_action == "request_clarification":
            return clarify(plan.clarification_question, plan.user_explanation)
        if plan.recommended_action in {"decline_modification", "suggest_alternative_recipe"}:
            return reply("text", plan.user_explanation, {"adaptation": decision})
        introduced = {
            c.replacement.name.casefold() if c.replacement else c.ingredient.casefold()
            for c in plan.changes
            if c.action in {"add_ingredient", "substitute"}
        }
        extra = []
        for step in plan.instruction_changes:
            for name in step.uses:
                if name.casefold() in introduced:
                    continue
                try:
                    _ingredient(recipe, name)
                except ValueError:
                    extra.append(name)
        if extra:
            options = ", ".join(dict.fromkeys(extra))
            return clarify(
                f"Which of these do you have available — {options}?",
                "A variation could work, but it uses ingredients outside the current recipe.",
            )
        try:
            history, session = _stage_revision(state, plan, request, evidence)
        except StaleIngredientReference as exc:
            if not catalog.client or not any(
                c.action in {"omit", "substitute"} for c in plan.changes
            ):
                raise
            plan = correct_step(recipe, plan, exc.step_id)
            decision["instruction_changes"] = [
                r.model_dump(mode="json") for r in plan.instruction_changes
            ]
            history, session = _stage_revision(state, plan, request, evidence)
    except ValueError as exc:
        # A failed proposed variation must not leave an invalid instruction as a user task.
        if (
            plan
            and plan.recommended_action == "suggest_variation"
            and not plan.preserves_dish_identity
        ):
            affected = ", ".join(
                c.ingredient for c in plan.changes if c.action in {"omit", "substitute"}
            )
            if affected:
                return clarify(
                    "Which other ingredients do you have for a different version?",
                    f"Changing {affected} would make this a different dish. I can’t safely apply that variation as written.",
                )
        return clarify(str(exc))
    candidate = history.draft_recipe
    public = {
        "proposal_id": uuid4().hex,
        "adaptation": decision,
        "summary": plan.user_explanation,
        "operations": [{"operation": c.action, "ingredient": c.ingredient} for c in plan.changes],
        "preview": get_recipe_summary(candidate),
        "sources": [{k: v for k, v in e.items() if k != "text"} for e in evidence],
        "notes": ["Would you like me to apply these changes?"],
    }
    if session and any(r.step_id in session.active_steps for r in plan.instruction_changes):
        public["notes"].append("Approve only if you have not started the affected action.")
    proposal = {
        **public,
        "kind": "adaptation",
        "recipe_id": h["recipe_id"],
        "base_recipe_version": h["current"],
        "session_id": s["session_id"],
        "request": request,
        "plan": plan.model_dump(mode="json"),
        "evidence": evidence,
        "results": [],
    }
    return reply("modification_proposal", plan.user_explanation, public, pending_proposal=proposal)


def commit_adaptation(s: CookMateState) -> dict:
    """Validate and commit an approved proposal as one reversible version."""
    proposal = s["pending_proposal"]
    if proposal["session_id"] != s["session_id"]:
        raise ValueError("That proposal belongs to another session.")
    plan = AdaptationDecision.model_validate(proposal["plan"])
    history, session = _stage_revision(s, plan, proposal["request"], proposal["evidence"])
    recipe = history.draft_recipe
    changes = {
        "recipe_history": export_history(history),
        "pending_proposal": None,
        "pending_request": None,
        "missing_ingredient_ids": [],
        "checklist_for": None,
        "role_assessments": {},
        "tool_results": [
            {
                "tool": "adapt_recipe",
                "status": "success",
                "version": history.current_version,
                "operations": proposal["operations"],
            }
        ],
    }
    if session:
        changes["session"] = session
    return {
        **changes,
        "response": {
            "type": "cooking_tasks" if session else "recipe_preview",
            "message": f"Updated {recipe.recipe.name} · version {history.current_version}.",
            "data": {} if session else get_recipe_summary(recipe),
        },
    }
