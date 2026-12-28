"""Shared review and cooking state, approval transitions and public display responses."""

import logging
import re
from copy import deepcopy
from datetime import datetime
from uuid import uuid4

from src.agents.guidance import prepare_tips
from src.agents.planner import assess_adaptation, repair_adaptation, review_consistency
from src.agents.review import pan_hazard
from src.ingestion.enrichment import applicable_enrichment, serving_count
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
from src.tools.consistency import RecipeConsistencyError, validate_consistency
from src.tools.edits import adapt_recipe, scheduled_minutes
from src.tools.history import export_history, restore_history
from src.tools.ingredients import _ingredient, _mentions, _name_index
from src.tools.scheduling import cooking_schedule
from src.tools.sessions import (
    cooking_tasks,
    export_cooking_session,
    restore_cooking_session,
    revise_session,
)
from src.tools.summary import _recipe_key, get_recipe_summary
from src.tools.validation import (
    AdaptationIssue,
    _contains,
    unsafe_change,
    validate_adaptation,
)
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


def cooking_state(review: AgentState, *, context: CookMateState | None = None) -> CookMateState:
    """Continue the exact approved conversation in the cooking graph."""
    session = review["cooking_session"]
    if review["status"] != "approved" or session is None:
        raise ValueError("Approve the recipe before entering the cooking graph.")
    state = initialise_cookmate_state(review["session_id"])
    if context is not None:
        if context["session_id"] != session.session_id:
            raise ValueError("Review context belongs to a different session.")
        for key in (
            "preferences",
            "available_equipment",
            "available_time_minutes",
            "missing_names",
            "role_assessments",
            "recipe_enrichment",
            "serving_baseline",
        ):
            state[key] = deepcopy(context.get(key))
    state.update(review_update(review), phase="cooking")
    state.update(
        event="start_cooking",
        payload={"recipe_id": session.recipe_id, "version": session.recipe_version},
        response={"type": "cooking_tasks", "message": "Ready to cook."},
    )
    prepare_tips(state, session)
    state["cooking_session"] = export_cooking_session(session)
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
        if running and session["current_step"] not in session["completed_steps"]:
            if session["active_steps"]:
                actions.append("complete_step")
            if session["available_next_steps"] or len(session["active_steps"]) > 1:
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


def confirmed_baseline(s: CookMateState) -> int | None:
    """A confirmed starting batch count is valid only for that exact draft."""
    history, baseline = s["recipe_history"], s.get("serving_baseline")
    if (
        history
        and baseline
        and (baseline["recipe_id"], baseline["version"])
        == (history["recipe_id"], history["current"])
    ):
        return baseline["servings"]
    return None


def available_actions(s: CookMateState, catalog: RecipeCatalog | None = None) -> list[str]:
    """Offer controls that the current phase and outstanding decisions can handle."""
    phase = s["phase"]
    if phase == ENDED:
        return []
    if phase == DONE:
        return ["end_session"] if s.get("feedback") else ["submit_feedback", "end_session"]
    if phase == COOK:
        return _cooking_actions(s)
    if s["pending_proposal"]:
        if phase != REVIEW:
            return ["question", "cancel"]
        return ["accept_proposal", "reject_proposal", "user_message", "question", "cancel"]
    if s["pending_request"]:
        if phase != REVIEW:
            return ["question", "cancel"]
        return ["user_message", "question", "cancel"]
    if phase == DISCOVERY:
        if s["recommendations"]:
            return ["select_recipe", "search_recipes"]
        return ["load_home", "browse_recipes", "search_recipes"]
    if phase == INGREDIENTS:
        return ["submit_ingredients", "question", "cancel"]
    if phase == TIME:
        return ["submit_time", "question", "cancel"]
    if phase == SERVINGS:
        recipe = restore_history(s["recipe_history"]).draft_recipe
        action = (
            "set_servings"
            if serving_count(recipe) is not None or confirmed_baseline(s)
            else "confirm_serving_baseline"
        )
        return [action, "back_to_review", "question"]
    history = s["recipe_history"]
    if phase == FINAL:
        ref = {"recipe_id": history["recipe_id"], "version": history["current"]}
        primary = "start_cooking" if s["checklist_for"] == ref else "confirm_checklist"
        return [primary, "set_servings", "back_to_review", "question"]
    if phase == REVIEW:
        actions = []
        if catalog and len(catalog.cooking_methods.get(history["recipe_id"], [])) > 1:
            actions.append("select_cooking_method")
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
            "question",
            "back_to_home",
        ]
    raise ValueError(f"Unknown session phase {phase!r}.")


def conversational_message(message: str) -> str:
    """Keep common citation formats in metadata, out of the cook's answer."""
    message = re.sub(r"\[([^\]\n]+)\]\(https?://[^\s)]+\)", r"\1", message)
    message = re.sub(r" ?\[(?:sources?\s*)?\d+(?:\s*,\s*\d+)*\]", "", message, flags=re.I)
    return re.sub(r"https?://[^\s<>]+", "", message).strip()


def blocking_request(state: CookMateState) -> dict | None:
    """Ignore advisory chat holds saved by older versions."""
    request = state.get("pending_request")
    kind = (request or {}).get("kind")
    if kind == "unanswered_question" or (state["phase"] == COOK and kind == "adaptation"):
        return None
    return request


def render_response(
    s: CookMateState, catalog: RecipeCatalog | None = None, *, now: datetime | None = None
) -> dict:
    """Render the post-turn state without leaking draft history or model internals."""
    reply = s["response"]
    data = dict(reply.get("data") or {})
    if s["phase"] == COOK:
        session = s.get("session") or restore_cooking_session(s["cooking_session"])
        data["schedule"] = cooking_schedule(
            session,
            now=now,
            equipment=s.get("available_equipment"),
            unavailable=tuple(s["preferences"].get("unavailable_equipment", [])),
            pending=bool(s.get("pending_request") or s.get("pending_proposal")),
        )
    if reply["type"] == "cooking_tasks":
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
    if history and s["phase"] not in {DISCOVERY, ENDED}:
        recipe = s["session"].recipe if s.get("session") else restore_history(history).draft_recipe
        if (report := applicable_enrichment(s, recipe)) is not None:
            data["enrichment"] = {
                "findings": report["findings"],
                "sources": report["sources"],
            }
        if s["phase"] == SERVINGS:
            data["serving_baseline"] = confirmed_baseline(s)
            if s["response"]["type"] == "numeric_input" and serving_count(recipe) is None:
                data.update(recipe_id=history["recipe_id"], version=history["current"])
        if baseline := s.get("serving_baseline"):
            if baseline["recipe_id"] == history["recipe_id"]:
                data["baseline_confirmation"] = baseline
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
    else:
        data.pop("pending_question", None)
    actions = available_actions(s, catalog)
    if any(s["phase"] not in RULES[action][1] for action in actions):
        raise ValueError("Response contains an action outside the current phase.")
    return GraphResponse(
        type=reply["type"],
        message=conversational_message(reply["message"]),
        data=data,
        available_actions=actions,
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


def _stage_revision(state, plan, request, evidence, *, preview: bool = True):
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

    def schedule(recipe):
        return [(step.step_id, step.duration, step.dependencies) for step in recipe.instructions]

    if budget is not None and (
        state.get("event") == "submit_time"
        or plan.recommended_action == "modify_technique"
        or schedule(before) != schedule(candidate)
    ):
        elapsed = scheduled_minutes(candidate)
        if elapsed is None:
            raise AdaptationIssue(
                "missing_information",
                "The revised schedule has an unknown duration.",
                "How long do the remaining untimed steps usually take?",
            )
        if elapsed > budget:
            raise AdaptationIssue(
                "feasibility",
                "The revised schedule exceeds your time limit.",
                "Can you allow more time or would you prefer a quicker dish?",
            )
    concerns = validate_consistency(before, candidate)
    history.save_draft(candidate, plan.user_explanation)
    session = None
    if state["phase"] == COOK:
        history.approve(expected_version=history.current_version)
        session = revise_session(restore_cooking_session(state["cooking_session"]), history)
    checked = review_consistency(candidate, concerns) if preview else 0
    return history, session, checked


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

    def record_plan(plan, evidence):
        decision = plan.model_dump(mode="json", exclude_none=True)
        decision["instruction_changes"] = [
            r.model_dump(mode="json") for r in plan.instruction_changes
        ]
        decision["evidence_basis"] = "retrieved" if evidence else "general_culinary_knowledge"
        base["decision"] = decision
        roles = [
            *plan.changes,
            *(item for group in plan.compound_replacements for item in group.originals),
        ]
        base["role_assessments"] = {
            "version": h["current"],
            "roles": [
                item.model_dump(include={"ingredient", "primary_role", "functional_roles"})
                for item in roles
            ],
        }
        return decision

    def stage(plan, evidence):
        if unsafe_change(plan.model_dump_json()):
            raise AdaptationIssue("safety", "The proposal contained an unsafe change.")
        if state["phase"] == COOK and plan.uncertainty != "low":
            raise AdaptationIssue("missing_information", "The proposed change to the remaining steps is uncertain.")
        introduced = {
            c.replacement.name.casefold() if c.replacement else c.ingredient.casefold()
            for c in plan.changes
            if c.action in {"add_ingredient", "substitute"}
        } | {
            part.name.casefold()
            for group in plan.compound_replacements
            for part in group.replacements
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
            raise AdaptationIssue(
                "missing_information",
                "An instruction uses an undeclared ingredient.",
                f"Which of these do you have available — {options}?",
            )
        return _stage_revision(state, plan, request, evidence)

    try:
        plan, evidence = assess_adaptation(state, recipe, request, catalog)
        decision = record_plan(plan, evidence)
        if unsafe_change(plan.model_dump_json()):
            raise AdaptationIssue("safety", "The proposal contained an unsafe change.")
        if plan.recommended_action == "request_clarification":
            return clarify(plan.clarification_question, plan.user_explanation)
        if plan.recommended_action in {"decline_modification", "suggest_alternative_recipe"}:
            data = {"adaptation": decision}
            if plan.failure_reason == "safety":
                data["severity"] = "warning"
            return reply("text", plan.user_explanation, data)
        try:
            history, session, semantic_checks = stage(plan, evidence)
        except ValueError as exc:
            if isinstance(exc, AdaptationIssue) and exc.kind != "technical":
                raise
            plan, evidence = repair_adaptation(
                state, recipe, request, plan, evidence, str(exc)[:1200]
            )
            decision = record_plan(plan, evidence)
            if plan.recommended_action == "request_clarification":
                return clarify(plan.clarification_question, plan.user_explanation)
            if plan.recommended_action in {"decline_modification", "suggest_alternative_recipe"}:
                data = {"adaptation": decision}
                if plan.failure_reason == "safety":
                    data["severity"] = "warning"
                return reply("text", plan.user_explanation, data)
            history, session, semantic_checks = stage(plan, evidence)
    except ValueError as exc:
        logging.getLogger(__name__).debug("Adaptation validation failed", exc_info=exc)
        category = exc.kind if isinstance(exc, AdaptationIssue) else "technical"
        base.setdefault("decision", {})["validation"] = category
        if isinstance(exc, RecipeConsistencyError):
            base["decision"]["consistency"] = {
                "status": "failed",
                "findings": [finding.public_metadata() for finding in exc.findings],
            }
        if category == "safety":
            return reply(
                "text",
                "I can’t recommend that change safely. Keep the original precaution.",
                {"severity": "warning"},
            )
        if isinstance(exc, AdaptationIssue) and exc.question:
            prefix = {
                "identity": "That change affects what defines this dish.",
                "cooking_progress": "That would change work already underway or completed.",
                "feasibility": "This change doesn’t fit the recipe or your current setup.",
            }.get(category)
            return clarify(exc.question, f"{prefix} {exc.question}" if prefix else "")
        if state["phase"] == COOK:
            return reply("text", "I couldn’t validate the change for the remaining steps.")
        return clarify("I couldn’t validate the revised steps. Which part of the change should we try first?")
    candidate = history.draft_recipe
    decision["consistency"] = {"status": "passed", "semantic_checks": semantic_checks}
    public = {
        "proposal_id": uuid4().hex,
        "adaptation": decision,
        "summary": plan.user_explanation,
        "operations": [{"operation": c.action, "ingredient": c.ingredient} for c in plan.changes]
        + [
            {
                "operation": "compound_substitution",
                "ingredient": ", ".join(item.ingredient for item in group.originals),
                "replacements": [part.name for part in group.replacements],
            }
            for group in plan.compound_replacements
        ],
        "preview": {
            **get_recipe_summary(candidate),
            "instructions": [
                {"step_id": step.step_id, "action": step.action}
                for step in candidate.instructions
            ],
        },
        "sources": [{k: v for k, v in e.items() if k != "text"} for e in evidence],
        "notes": ["Would you like me to apply these changes?"],
    }
    estimates = [c.ingredient for c in plan.changes if c.quantity_estimated]
    if estimates:
        names = ", ".join(estimates)
        public["notes"].append(f"Proposed amounts for {names} are estimates for this batch.")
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
        "snapshot_key": _recipe_key(candidate),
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
    snapshot_key = proposal.get("snapshot_key")
    constraints = {}
    if s["phase"] == COOK:
        current = restore_history(s["recipe_history"]).draft_recipe
        constraints = _constraints(s, current, proposal["request"])
    history, session, _ = _stage_revision(
        {**s, **constraints},
        plan,
        proposal["request"],
        proposal["evidence"],
        preview=snapshot_key is None,
    )
    recipe = history.draft_recipe
    if snapshot_key and _recipe_key(recipe) != snapshot_key:
        raise ValueError(
            "This recipe differs from the preview. Review a fresh proposal before approving."
        )
    changes = {
        **constraints,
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
            "message": f"Updated {recipe.recipe.name}.",
            "data": {} if session else get_recipe_summary(recipe),
        },
    }
