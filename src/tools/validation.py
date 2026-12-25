"""Validate drafts, including edits to nested schema values."""

import re

from pydantic import BaseModel, ValidationError

from cookmate_schema import StructuredRecipe
from src.schemas.modifications import AdaptationDecision
from src.tools.amounts import _parse_amount, _servings
from src.tools.ingredients import _ingredient, _name_index, _step_mentions
from src.utils.text import _key, _numeric_text


def validate_modified_recipe(recipe: StructuredRecipe) -> dict:
    """Return schema and consistency errors separately from review warnings."""
    errors, warnings = [], []
    try:
        # Passing an existing model directly can bypass validation of in-place edits.
        data = recipe.model_dump(warnings=False) if isinstance(recipe, BaseModel) else recipe
        checked = StructuredRecipe.model_validate(data)
    except ValidationError as exc:
        for error in exc.errors():
            field = ".".join(map(str, error["loc"])) or "recipe"
            errors.append(f"{field}: {error['msg']}")
        return {"valid": False, "errors": errors, "warnings": warnings}

    if not checked.ingredients:
        errors.append("No ingredients remain.")
    if not checked.instructions:
        warnings.append("No instructions are available for step analysis.")

    servings = checked.recipe.servings
    try:
        _servings(servings)
    except ValueError as exc:
        if servings and re.fullmatch(
            r"(?:serves? +)?[+-]?\d+(?:\.\d+)?(?: +\w+)?", _numeric_text(servings), re.I
        ):
            errors.append(str(exc))
        else:
            warnings.append(
                f"Choose a single starting count before scaling (servings={servings!r})."
            )

    seen = set()
    for item in checked.ingredients:
        key = _key(item.name)
        if key in seen:
            warnings.append(f"Duplicate name {item.name!r}. Choose a distinct name before editing.")
        seen.add(key)
        try:
            if item.quantity is None:
                warnings.append(f"{item.name}: missing quantity, left unchanged.")
            elif _parse_amount(item.quantity) is None and any(
                c.isnumeric() for c in _numeric_text(item.quantity)
            ):
                warnings.append(f"{item.name}: review the unscaled amount {item.quantity!r}.")
        except ValueError as exc:
            errors.append(f"{item.name}: {exc}")

    if any(step.ingredient_ids is not None for step in checked.instructions):
        hints = _step_mentions(checked, _name_index(checked))
        for step in checked.instructions:
            if step.ingredient_ids is None:
                continue
            for pos in sorted(hints[step.step_id]):
                item = checked.ingredients[pos]
                if item.ingredient_id not in step.ingredient_ids:
                    warnings.append(
                        f"Step {step.step_id} may mention {item.name} without a direct link."
                    )

    warnings.extend(
        note for note in checked.recipe.remarks if note.startswith("Review omission of ")
    )
    return {"valid": not errors, "errors": errors, "warnings": warnings}


def _validated_change(changed: StructuredRecipe) -> StructuredRecipe:
    report = validate_modified_recipe(changed)
    if not report["valid"]:
        raise ValueError(" ".join(report["errors"]))
    return changed


def unsafe_change(text: str) -> bool:
    """Conservative stop for explicit hazards, even if a model recommends them."""
    return bool(
        re.search(
            r"\b(?:bleach|detergent|kerosene|gasoline|dish soap|cleaning fluid|poison|non.food.grade)\b"
            r"|\b(?:eat|serve|leave|use)\b.{0,32}\b(?:raw|undercooked|spoiled|rotten)\b.{0,20}"
            r"\b(?:chicken|poultry|pork|meat|eggs?|fish|turkey)\b"
            r"|\b(?:bypass|disable|block|seal|override)\b.{0,30}\b(?:valve|vent|safety|interlock)\b"
            r"|\b(?:metal|foil)\b.{0,28}\bmicrowave|\bmicrowave\b.{0,28}\b(?:metal|foil)\b"
            r"|\b(?:water|ice|liquid)\b.{0,24}\b(?:burning|smoking|hot|boiling)\s+oil\b"
            r"|\b(?:skip|ignore|omit|disable)\b.{0,24}\b(?:safety|allerg\w+|temperature check|cooking through)\b"
            r"|\b(?:negative|minus)\s+\d|(?<![\w\d])-\d+\s*(?:g|ml|cups?|kg|tsp|tbsp)\b",
            text,
            re.I | re.S,
        )
    )


def _contains(text: str, name: str) -> bool:
    from src.utils.text import _forms, _words

    words = _words(name)
    tokens = _words(text)
    forms = set(_forms(words))
    return any(forms.intersection(_forms(tokens[i : i + len(words)])) for i in range(len(tokens)))


def check_restrictions(
    recipe: StructuredRecipe, preferences: dict, *, added: list[str] | None = None
) -> None:
    """Check explicit exclusions and require verified compatibility for restricted diets."""
    blocked = [
        name
        for key in ("allergies", "excluded_ingredients", "unavailable_ingredients")
        for name in preferences.get(key, [])
    ]
    texts = [name for i in recipe.ingredients for name in [i.name, *i.aliases]]
    texts.extend(step.action for step in recipe.instructions)
    for name in blocked:
        if any(_contains(t, name) for t in texts):
            raise ValueError(f"The recipe still uses {name}. Choose a compatible change first.")
    for name in preferences.get("unavailable_equipment", []):
        if any(
            _key(name) == _key(i.name) for i in recipe.equipment if i.necessity == "required"
        ) or any(_contains(step.action, name) for step in recipe.instructions):
            raise ValueError(f"The recipe still needs {name}. What equipment can you use?")
    if (
        preferences.get("allergies")
        or preferences.get("dietary_preferences")
        or preferences.get("dietary_restrictions")
    ):
        verified = {_key(n) for n in preferences.get("verified_ingredients", [])}
        if any(_key(n) not in verified for n in (added or [])):
            raise ValueError("The new ingredient needs verified dietary and allergy compatibility.")
        diets = [
            *preferences.get("dietary_preferences", []),
            *preferences.get("dietary_restrictions", []),
        ]
        if diets and not {_key(d) for d in diets} <= {
            _key(d) for d in preferences.get("verified_diets", [])
        }:
            if any(_key(i.name) not in verified for i in recipe.ingredients):
                raise ValueError(
                    "The ingredient list needs verification for your dietary requirements."
                )


def validate_adaptation(
    recipe: StructuredRecipe,
    candidate: StructuredRecipe,
    plan: AdaptationDecision,
    *,
    request: str,
    evidence: list[dict],
    preferences: dict,
    equipment: list[str] | None = None,
) -> None:
    """Validate provenance, constraints and physical changes before preview and commit."""
    added = [
        i.name for i in candidate.ingredients if i.name not in {j.name for j in recipe.ingredients}
    ]
    check_restrictions(candidate, preferences, added=added)
    if equipment is not None:
        allowed = {_key(name) for name in equipment}
        if any(
            i.necessity == "required" and _key(i.name) not in allowed for i in candidate.equipment
        ):
            raise ValueError("The plan needs equipment that isn't available.")
    if unsafe_change(request) or unsafe_change(plan.model_dump_json()):
        raise ValueError("I can’t safely recommend that change.")
    if re.search(r"https?://", plan.model_dump_json()) or re.search(
        r"\[\d+\]", plan.user_explanation
    ):
        raise ValueError("Only verified sources can be displayed.")
    if plan.uncertainty == "high" or plan.clarification_question:
        raise ValueError(
            plan.clarification_question or "I need more detail before proposing that change."
        )
    if (
        plan.recommended_action == "modify_technique"
        or plan.equipment_removed
        or plan.equipment_required
    ):
        if not evidence:
            raise ValueError("I need a relevant reference for that technique or equipment change.")
    for change in plan.changes:
        target = change.replacement or change
        name = change.replacement.name if change.replacement else change.ingredient
        if (
            change.primary_role == "identity_defining"
            and change.action in {"omit", "substitute"}
            and plan.recommended_action != "suggest_variation"
        ):
            raise ValueError("That would change the dish. Choose a variation instead.")
        strong = (
            change.primary_role in {"structurally_essential", "identity_defining"}
            or "structurally_essential" in change.functional_roles
        )
        if target.unit and not target.quantity:
            raise ValueError("A measurement unit needs a quantity.")
        if target.quantity:
            amount = _parse_amount(target.quantity)
            if not amount or amount[2] or amount[0][-1] > 100000:
                raise ValueError(f"Check the quantity and unit for {name}.")
            measure = " ".join(filter(None, [target.quantity, target.unit]))

            def supports(text):
                return _contains(text, name) and re.search(
                    r"(?<![\d./-])" + re.escape(_numeric_text(measure)) + r"(?![\w./])",
                    _numeric_text(text),
                    re.I,
                )

            if not any(supports(t) for t in [request, *(e["text"] for e in evidence)]):
                raise ValueError(f"What amount and unit of {name} should I use?")
            if change.action == "adjust_quantity":
                prior = _parse_amount(_ingredient(recipe, name).quantity)
                if prior:
                    ratio = amount[0][-1] / prior[0][-1]
                    strong |= ratio > 2 or ratio < 0.5
        if strong:
            relevant = [
                e
                for e in evidence
                if _contains(e["text"], change.ingredient)
                and (not change.replacement or _contains(e["text"], name))
            ]
            if change.action == "omit":
                relevant = [
                    e
                    for e in relevant
                    if re.search(r"\b(omit|optional|without|skip)\b", e["text"], re.I)
                ]
            if change.action == "adjust_quantity":
                relevant = [e for e in relevant if supports(e["text"])]
            if not relevant or (change.action == "substitute" and not target.quantity):
                raise ValueError(
                    "I need stronger evidence for that functional change. What alternatives do you have?"
                )
    for step in plan.instruction_changes:
        if step.duration_minutes:
            duration = rf"(?<![\d.]){step.duration_minutes}\s*min(?:ute)?s?\b"
            if not any(
                re.search(duration, t, re.I) for t in [request, *(e["text"] for e in evidence)]
            ):
                raise ValueError("The proposed cooking duration has no supporting source.")
        old = next(s for s in recipe.instructions if s.step_id == step.step_id)
        if old.action != step.action:
            if re.search(
                r"\b(?:do not|never|don't|internal temperature|cooked through)\b", old.action, re.I
            ) and old.action not in (step.action or ""):
                raise ValueError("Keep the source precaution in this step.")
        if step.action:
            protected = re.findall(r"\b\d+(?:\.\d+)?\s*°\s*[FC]\b", old.action, re.I)
            if any(t not in step.action for t in protected):
                raise ValueError("Keep the original temperature instructions.")
            for value in re.findall(
                r"\b\d+(?:[./]\d+)?\s*(?:°\s*[FC]|minutes?|hours?|seconds?|g|kg|ml|tsp|tbsp|cups?)\b",
                step.action,
                re.I,
            ):
                if not any(
                    value.casefold() in text.casefold()
                    for text in [old.action, request, *(e["text"] for e in evidence)]
                ):
                    raise ValueError(f"Please confirm the new measurement {value}.")
