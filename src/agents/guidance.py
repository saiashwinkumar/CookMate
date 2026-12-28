"""Optional advisory language for approved actions. Never rewrite a recipe here."""

import re

from src.agents.planner import adaptation_context
from src.agents.review import AgentTools
from src.config import settings
from src.ingestion.enrichment import applicable_enrichment
from src.schemas.cooking import CookingSession, InstructionTips
from src.skills import cooking_skill
from src.tools.validation import unsafe_change


def prepare_tips(state: dict, session: CookingSession) -> None:
    """One optional batch per approved version. Navigation and recovery need no new call."""
    if not settings.ENABLE_INSTRUCTION_TIPS or session.tips_version == session.recipe_version:
        return
    session.tips_version = session.recipe_version
    recipe = session.recipe
    context = adaptation_context(state, recipe, "")
    remaining = {s.step_id for s in recipe.instructions} - set(session.completed_steps)
    remaining.difference_update(tip.step_id for tip in session.instruction_tips)
    if not remaining:
        return
    report = applicable_enrichment(state, recipe) or {}
    try:
        raw = AgentTools()._chat(
            cooking_skill("instruction_simplification"),
            {
                "recipe": context["recipe"],
                "approved_changes": context["approved_changes"],
                "recoveries": context["recoveries"],
                "constraints": context["constraints"],
                "requested_steps": sorted(remaining),
                "advisory_notes": report.get("findings", []),
            },
            InstructionTips.model_json_schema(),
        )
        tips = InstructionTips.model_validate_json(raw).tips
    except (ConnectionError, ValueError):
        return  # An unavailable or malformed optional explanation never blocks cooking.
    for item in tips:
        if (
            item.step_id not in remaining
            or unsafe_change(item.tip)
            or re.search(
                r"\d|°|\b(?:safe|temperature|minutes?|seconds?|instead|skip|replace|ignore|substitute)\b",
                item.tip,
                re.I,
            )
        ):
            continue
        session.instruction_tips.append(item)
        remaining.remove(item.step_id)
