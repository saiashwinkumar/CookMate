"""Plan recipe operations and evaluate adaptive changes without mutating the recipe."""

import json
import re

import ollama
from pydantic import ValidationError

from cookmate_schema import StructuredRecipe
from src.agents.review import AgentTools
from src.config import settings
from src.prompts.modifications import CORRECT_PLAN, KEEP_CLARIFICATION, PLAN_REQUEST
from src.retrieval.catalog import RecipeCatalog, adaptation_evidence
from src.schemas.modifications import AdaptationDecision, ModificationPlan, StepRevision


def parse_modification_request(request: str, *, model: str | None = None) -> ModificationPlan:
    """Translate a single user message into ordered operations, without executing them."""
    if not isinstance(request, str) or not request.strip():
        raise ValueError("Enter a non-empty modification request.")

    schema = ModificationPlan.model_json_schema()
    messages = [
        {"role": "system", "content": PLAN_REQUEST + json.dumps(schema, ensure_ascii=False)},
        {"role": "user", "content": request.strip()},
    ]
    pending = None
    for attempt in range(2):
        reply = ollama.chat(
            model=model or settings.LLM_MODEL,
            messages=messages,
            format=schema,
            stream=False,
            think=settings.LLM_THINK,
            options=settings.PLANNER_OPTIONS,
        )
        content = reply["message"]["content"]
        try:
            plan = ModificationPlan.model_validate_json(content)
        except ValidationError as exc:
            if pending is not None:
                return pending  # Keep the original question if the recovery result is invalid.
            if attempt:
                raise ValueError("Ollama returned an invalid modification plan twice.") from exc
            feedback = CORRECT_PLAN + exc.json(include_input=False, include_url=False)
        else:
            if pending is not None:
                # A second pass cannot resolve a question on the user's behalf.
                return ModificationPlan(
                    modifications=plan.modifications,
                    requires_clarification=True,
                    clarification_question=pending.clarification_question,
                )
            if plan.modifications or attempt:
                return plan
            pending = plan
            feedback = KEEP_CLARIFICATION
        messages.extend(
            [
                {"role": "assistant", "content": content},
                {"role": "user", "content": feedback},
            ]
        )


def adaptation_requested(message: str) -> bool:
    """Route explicit changes and feasibility questions before the read-only FAQ path."""
    return bool(
        re.search(
            r"\b(?:don['’]?t have|do not have|haven['’]?t got|have no|no more|out of|ran out|missing|unavailable|"
            r"can['’]?t (?:use|find|get)|only have|instead(?: of)?|substitut\w*|replace\w*|swap|omit|"
            r"leave out|skip|without|remove|add|allerg\w*|avoid|variation|alternative|"
            r"(?:can|could|may|should) (?:i|we) (?:use|make|cook|prepare|switch|change|reduce|increase)|"
            r"(?:make|want) (?:this|it) (?:vegan|vegetarian)|"
            r"(?:double|triple|quarter) (?!the servings?\b|servings?\b))\b",
            message,
            re.I,
        )
    )


def adaptation_context(state: dict, recipe, request: str) -> dict:
    """Use the actual draft and current kitchen, never a previous unapproved snapshot."""
    h = state["recipe_history"]
    progress = state.get("cooking_session") or {}
    cache = state.get("role_assessments") or {}
    constraints = {
        k: state[k]
        for k in (
            "preferences",
            "available_equipment",
            "available_time_minutes",
            "missing_names",
            "search_criteria",
        )
        if state.get(k) is not None
    }
    ancestry = set()
    version = h["current"]
    while version is not None:
        ancestry.add(version)
        version = h["parents"][version]
    return {
        "recipe": recipe.model_dump(mode="json", exclude_none=True, exclude={"metadata"}),
        "constraints": constraints,
        "prior_roles": cache.get("roles", []) if cache.get("version") == h["current"] else [],
        "approved_changes": [
            e["operation"]
            for e in h["events"]
            if e.get("action") == "edit" and e["version"] in ancestry
        ][-4:],
        "cooking": {
            k: progress[k]
            for k in (
                "status",
                "completed_steps",
                "active_steps",
                "current_step",
                "active_timers",
                "ingredients_consumed",
            )
            if k in progress
        },
        "recoveries": [
            i["instruction"]
            for i in progress.get("modification_history", [])
            if i.get("action") == "recovery"
        ],
        "recent_messages": state["conversation_history"][-4:],
        "request": request,
    }


def assess_adaptation(
    state: dict, recipe: StructuredRecipe, request: str, catalog: RecipeCatalog
) -> tuple[AdaptationDecision, list[dict]]:
    """Use one structured call for roles and edits, retrieving more only when warranted."""
    instructions = (settings.SKILLS_DIR / "recipe_adaptation" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    context = adaptation_context(state, recipe, request)
    schema = AdaptationDecision.model_json_schema()
    schema["required"] += [
        "changes",
        "instruction_changes",
        "preserves_dish_identity",
        "expected_impact",
        "evidence_references",
        "variation_name",
        "clarification_question",
    ]
    schema["$defs"]["IngredientChange"]["required"] += ["can_omit", "replacement_required"]
    agent = AgentTools()
    evidence = adaptation_evidence(catalog, state["recipe_history"]["recipe_id"], recipe, request)
    for attempt in range(2):
        context["evidence"] = evidence
        schema["properties"]["evidence_references"] = (
            {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": len(evidence)}}
            if evidence
            else {"const": []}
        )
        raw = agent._chat(instructions, context, schema)
        try:
            result = AdaptationDecision.model_validate_json(raw)
        except ValidationError as exc:
            if attempt:
                raise ValueError(
                    "I couldn't validate the proposed edit. Please clarify the change."
                ) from exc
            context["correction"] = exc.errors(
                include_input=False, include_context=False, include_url=False
            )[:2]
            context["previous_result"] = raw[:1400]
            continue
        refs = result.evidence_references
        if any(n < 1 or n > len(evidence) for n in refs):
            raise ValueError("The proposal cited an unavailable reference.")
        if (
            not attempt
            and not refs
            and catalog.client is not None
            and any(
                c.primary_role in {"structurally_essential", "identity_defining"}
                for c in result.changes
            )
            and result.recommended_action
            not in {"request_clarification", "decline_modification", "suggest_alternative_recipe"}
        ):
            more = adaptation_evidence(
                catalog, state["recipe_history"]["recipe_id"], recipe, request, deeper=True
            )
            if more != evidence:
                evidence = more
                continue
        return result, [evidence[n - 1] for n in dict.fromkeys(refs)]
    raise ValueError("Unable to validate the proposed edit.")


def correct_step(
    recipe: StructuredRecipe, plan: AdaptationDecision, step_id: int
) -> AdaptationDecision:
    """Retry only a contradictory instruction. Never relax a safety or evidence check."""
    step = next(s for s in recipe.instructions if s.step_id == step_id)
    prompt = (
        "Write one corrected recipe instruction using the changes supplied. "
        "Do all remaining work. Never name the removed ingredients, even in a negative phrase. "
        "If the step only handles an omitted ingredient set action to null. Do not add quantities, "
        "dependencies or timings. Preserve safety requirements."
    )
    raw = AgentTools()._chat(
        prompt,
        {
            "original": step.model_dump(),
            "changes": [c.model_dump(exclude_none=True) for c in plan.changes],
        },
        StepRevision.model_json_schema(),
    )
    revision = StepRevision.model_validate_json(raw)
    if revision.step_id != step_id or revision.duration_minutes or revision.dependencies:
        raise ValueError("The corrected step changed the schedule.")
    revision.dependencies = None
    others = [r for r in plan.instruction_changes if r.step_id != step_id]
    return plan.model_copy(update={"instruction_changes": [*others, revision]})
