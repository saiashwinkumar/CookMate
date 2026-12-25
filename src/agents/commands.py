"""Parse and route the limited offline command grammar."""

import re
from collections.abc import Mapping

from cookmate_schema import StructuredRecipe
from src.schemas.modifications import CustomisationRequest
from src.tools.edits import (
    remove_optional_ingredient,
    scale_servings,
    update_ingredient_quantity,
)
from src.tools.ingredients import _lookup, _name_index
from src.tools.validation import validate_modified_recipe
from src.utils.text import _numeric_text, _words

_EDITS = {
    "scale": ("Serving adjustment", scale_servings, ("target_servings",)),
    "set_quantity": ("Quantity adjustment", update_ingredient_quantity, ("ingredient", "quantity")),
    "remove": ("Optional ingredient removal", remove_optional_ingredient, ("ingredient",)),
}
_DEFERRED = {
    "convert": ("Unit conversion", "Python + ingredient conversion data"),
    "adjust": ("Quantity adjustment", "Rules + LLM"),
    "substitute": ("Ingredient substitution", "RAG + LLM"),
    "diet": ("Dietary adaptation", "LLM + validation"),
    "equipment": ("Equipment substitution", "LLM + RAG"),
    "time": ("Time constraint", "Planning + feasibility validation"),
    "process": ("Process modification", "Planning + LLM"),
    "modify": ("Recipe modification", "LLM + validation"),
}


def _parse_command(recipe: StructuredRecipe, text: str) -> CustomisationRequest:
    text = re.sub(r"^please\s+", "", text.strip().rstrip(".?!"), flags=re.I)
    match = re.fullmatch(r"(?:make (?:this|it) for|scale to|serve) (.+)", text, re.I)
    if match:
        count = re.sub(r"\s+(?:people|servings?)$", "", match[1], flags=re.I)
        count = _numeric_text(count)
        if not count.isdecimal():
            raise ValueError("Specify one serving count.")
        return CustomisationRequest(intent="scale", target_servings=count)
    match = re.fullmatch(r"set (.+) to (.+)", text, re.I)
    if match:
        return CustomisationRequest(intent="set_quantity", ingredient=match[1], quantity=match[2])
    match = re.fullmatch(r"(?:remove|omit) (?:the )?(.+)", text, re.I)
    if match:
        name = match[1]
        # Only interpret a trailing role if the full phrase isn't itself an ingredient.
        if not _lookup(_name_index(recipe), _words(name)):
            name = re.sub(r"\s+garnish$", "", name, flags=re.I)
        return CustomisationRequest(intent="remove", ingredient=name)

    patterns = {
        "convert": r"convert .+ (?:to|into) .+",
        "adjust": r"(?:make (?:it|this) )?(?:less|more) .+",
        "substitute": r"(?:replace|swap) .+ (?:with|for) .+",
        "diet": r"make (?:it|this) (?:vegan|vegetarian|.+[- ]free|suitable for .+)",
        "equipment": r"(?:prepare|cook)(?: it| this)? without .+",
        "time": r"(?:finish|cook|prepare) (?:within|in|under) .+",
        "process": r"(?:reduce the number of|use fewer) .+",
        "modify": r"add (?:more )?.+",
    }
    for intent, pattern in patterns.items():
        if re.fullmatch(pattern, text, re.I):
            return CustomisationRequest(intent=intent)
    raise ValueError("Specify one change or supply a structured intent.")


def route_customisation(
    recipe: StructuredRecipe, request: str | Mapping | CustomisationRequest
) -> dict:
    """Dispatch a single validated intent. Never infer a measurement or an ingredient."""
    result = {
        "status": "needs_clarification",
        "modification_type": None,
        "method": None,
        "recipe": None,
    }
    try:
        recipe = StructuredRecipe.from_recipe(recipe)
        command = (
            _parse_command(recipe, request)
            if isinstance(request, str)
            else CustomisationRequest.model_validate(request)
        )
        if command.intent in _DEFERRED:
            kind, method = _DEFERRED[command.intent]
            return {**result, "status": "deferred", "modification_type": kind, "method": method}
        if command.intent not in _EDITS:
            raise ValueError("Unknown intent.")
        kind, tool, fields = _EDITS[command.intent]
        result.update(modification_type=kind, method="Python")
        args = command.model_dump(exclude_none=True, exclude={"intent"})
        if set(args) != set(fields):
            raise ValueError(f"Expected fields {fields} for {command.intent!r}.")
        changed = tool(recipe, **args)
    except ValueError as exc:
        return {**result, "reason": str(exc)}

    report = validate_modified_recipe(changed)
    status = "review" if report["warnings"] else "applied"
    return {**result, "status": status, "recipe": changed, "validation": report}


def cooking_command(
    text: str, *, step_id: int | None, proposal_id: str | None = None
) -> tuple[str, dict]:
    """Translate explicit kitchen controls into event names and payloads."""
    command, _, argument = text.strip().partition(" ")
    command = command.casefold()
    argument = argument.strip()
    if not command or (command == "done" and not argument):
        return "complete_step", {"step_id": step_id}
    controls = {
        "back": "previous_step",
        "return": "return_to_active",
        "timers": "check_timers",
        "pause": "pause_cooking",
        "resume": "resume_cooking",
        "steps": "show_instructions",
        "cancel": "cancel",
    }
    if not argument and command in controls:
        return controls[command], {}
    if not argument and command in {"approve", "reject"}:
        if not proposal_id:
            raise ValueError("There is no recovery proposal to decide.")
        return ("accept_proposal" if command == "approve" else "reject_proposal"), {
            "proposal_id": proposal_id,
        }
    if command == "timer":
        if not argument.isdecimal() or int(argument) < 1:
            raise ValueError("Enter timer followed by a positive number of seconds.")
        return "start_timer", {"step_id": step_id, "seconds": int(argument)}
    if command in {"ask", "problem"} and argument:
        return ("question" if command == "ask" else "problem"), {"message": argument}
    return "user_message", {"message": text.strip()}
