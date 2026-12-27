"""Validate drafts, including edits to nested schema values."""

import re

from pydantic import BaseModel, ValidationError

from cookmate_schema import StructuredRecipe
from src.schemas.modifications import AdaptationDecision, AdaptationFailure
from src.tools.amounts import SERVING_UNIT, _parse_amount, _servings
from src.tools.ingredients import _ingredient, _name_index, _step_mentions
from src.utils.text import _key, _numeric_text


class ScalingReviewRequired(ValueError):
    """A source-specific scaling rule has no supplied conversion formula."""


class AdaptationIssue(ValueError):
    """Classify a failed adaptation without exposing internal diagnostics to the cook."""

    def __init__(
        self,
        kind: AdaptationFailure,
        detail: str,
        question: str | None = None,
    ):
        self.kind = kind
        self.question = question
        super().__init__(detail)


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
            rf"(?:serves? +)?[+-]?\d+(?:\.\d+)?(?: +{SERVING_UNIT})?", _numeric_text(servings), re.I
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
    recipe: StructuredRecipe,
    preferences: dict,
    *,
    added: list[str] | None = None,
    pantry_alternatives: list[str] | None = None,
) -> None:
    """Check explicit exclusions and require verified compatibility for restricted diets."""
    blocked = [
        name for key in ("allergies", "excluded_ingredients") for name in preferences.get(key, [])
    ]
    texts = [name for i in recipe.ingredients for name in [i.name, *i.aliases]]
    texts.extend(step.action for step in recipe.instructions)
    for name in blocked:
        if any(_contains(t, name) for t in texts):
            if name in preferences.get("allergies", []):
                raise AdaptationIssue(
                    "safety", f"The recipe still contains the reported allergen {name}."
                )
            raise AdaptationIssue(
                "feasibility",
                f"The recipe still uses {name}. Choose a compatible change first.",
                f"What available ingredients could replace {name}?",
            )
    for name in preferences.get("unavailable_ingredients", []):
        pantry_texts = texts
        for alternate in pantry_alternatives or []:
            if _key(name) != _key(alternate):
                pattern = r"(?<!\w)" + re.escape(alternate) + r"(?!\w)"
                pantry_texts = [re.sub(pattern, "", text, flags=re.I) for text in pantry_texts]
        if any(_contains(text, name) for text in pantry_texts):
            raise AdaptationIssue(
                "feasibility",
                f"The recipe still requires unavailable {name}.",
                f"What available ingredients could replace {name}?",
            )
    for name in preferences.get("unavailable_equipment", []):
        if any(
            _key(name) == _key(i.name) for i in recipe.equipment if i.necessity == "required"
        ) or any(_contains(step.action, name) for step in recipe.instructions):
            raise AdaptationIssue(
                "feasibility", f"The recipe still needs {name}.", "What equipment can you use?"
            )
    if (
        preferences.get("allergies")
        or preferences.get("dietary_preferences")
        or preferences.get("dietary_restrictions")
    ):
        verified = {_key(n) for n in preferences.get("verified_ingredients", [])}
        if any(_key(n) not in verified for n in (added or [])):
            raise AdaptationIssue(
                "missing_information",
                "The new ingredient needs verified dietary and allergy compatibility.",
                "Can you verify that the replacement meets your dietary and allergy requirements?",
            )
        diets = [
            *preferences.get("dietary_preferences", []),
            *preferences.get("dietary_restrictions", []),
        ]
        if diets and not {_key(d) for d in diets} <= {
            _key(d) for d in preferences.get("verified_diets", [])
        }:
            if any(_key(i.name) not in verified for i in recipe.ingredients):
                raise AdaptationIssue(
                    "missing_information",
                    "The ingredient list needs verification for your dietary requirements.",
                    "Can you verify the recipe ingredients against your dietary requirements?",
                )


def _same_preparation_family(recipe, original, replacement) -> bool:
    from src.utils.text import _forms, _words

    preparation = {"chopped", "diced", "fresh", "grated", "minced", "peeled", "sliced", "crushed"}
    item = _ingredient(recipe, original)

    def forms(name):
        return set(_forms(tuple(word for word in _words(name) if word not in preparation))) - {()}

    return any(forms(name) & forms(replacement) for name in (item.name, *item.aliases))


def _supports_measure(text, name, quantity, unit):
    measure = " ".join(filter(None, [quantity, unit]))
    normalized = _numeric_text(text)
    pattern = r"(?<![\d./-])" + re.escape(_numeric_text(measure)) + r"(?![\w./])"
    for match in re.finditer(pattern, normalized, re.I):
        left = re.split(r"[,;\n.!?]", normalized[: match.start()])[-1].split()[-4:]
        right = re.split(r"[,;\n.!?]", normalized[match.end() :])[0].split()[:4]
        if _contains(" ".join(left), name) or _contains(" ".join(right), name):
            return True
    return False


def _validate_measure(target, name, request, evidence, *, bounded_estimate=False):
    if target.unit and not target.quantity:
        raise AdaptationIssue(
            "missing_information",
            "A measurement unit needs a quantity.",
            f"How much {name} do you want to use?",
        )
    if not target.quantity:
        if target.quantity_estimated:
            raise AdaptationIssue("technical", "An estimated quantity needs a stated amount.")
        return
    amount = _parse_amount(target.quantity)
    if not amount or amount[2] or amount[0][-1] > 100000:
        raise AdaptationIssue(
            "technical", f"Use a valid, realistic amount and a separate unit for {name}."
        )
    if target.quantity_estimated:
        if bounded_estimate:
            return
        raise AdaptationIssue(
            "missing_information",
            "This amount needs a measurement or applicable reference.",
            f"What measured amount of {name} can you use?",
        )
    if not any(
        _supports_measure(text, name, target.quantity, target.unit)
        for text in [request, *(source["text"] for source in evidence)]
    ):
        raise AdaptationIssue(
            "missing_information",
            f"No supporting measurement for {name}.",
            f"What amount and unit of {name} should this batch use?",
        )


def _validate_function(original, targets, action, plan, evidence, equivalent=False):
    if (
        original.primary_role == "identity_defining"
        and action in {"omit", "substitute"}
        and not equivalent
        and plan.recommended_action != "suggest_variation"
    ):
        raise AdaptationIssue(
            "identity",
            f"The change affects the defining ingredient {original.ingredient}.",
            "Would you like to try a named variation?",
        )
    strong = (
        original.primary_role == "structurally_essential"
        or (
            original.primary_role == "identity_defining"
            and action in {"omit", "substitute"}
            and not equivalent
        )
        or "structurally_essential" in original.functional_roles
    )
    if not strong:
        return
    relevant = [
        source
        for source in evidence
        if _contains(source["text"], original.ingredient)
        and all(_contains(source["text"], part.name) for part in targets)
    ]
    if action == "omit":
        relevant = [
            source
            for source in relevant
            if re.search(r"\b(omit|optional|without|skip)\b", source["text"], re.I)
        ]
    if action == "adjust_quantity":
        relevant = [
            source
            for source in relevant
            if _supports_measure(
                source["text"], original.ingredient, original.quantity, original.unit
            )
        ]
    if not relevant or any(part.quantity is None for part in targets):
        raise AdaptationIssue(
            "missing_information",
            "The functional change needs evidence and supported amounts.",
            f"What suitable alternatives or measured amounts do you have for {original.ingredient}?",
        )


_CRITICAL_PROCESS = re.compile(
    r"\b(?:canning|pasteuri[sz]\w*|sous[ -]vide|ferment\w*|pressure cook\w*|preserv\w*|curing)\b",
    re.I,
)
_SAFETY_SENSITIVE_FOOD = re.compile(
    r"\b(?:poultry|chicken|turkey|duck|eggs?|pork|beef|lamb|veal|meat|fish|salmon|tuna|"
    r"shellfish|shrimps?|prawns?|mussels?|raw milk|unpasteuri\w+)\b",
    re.I,
)
_HEAT_METHOD = re.compile(
    r"\b(?:boil\w*|simmer\w*|roast\w*|fry\w*|pressure\b|oven|bak\w*|steam\w*|"
    r"poach\w*|grill\w*|broil\w*|fried|saut[eé]\w*|sear\w*|microwav\w*|reheat\w*|cook\w*)\b",
    re.I,
)


def _bounded_flavour_estimate(recipe, change):
    if (
        change.action != "adjust_quantity"
        or not change.quantity
        or change.primary_role not in {"optional", "adjustable", "flavour_enhancing"}
        or any(
            re.search(r"bind|thicken|leaven|structur|preserv|safety|curing", role, re.I)
            for role in change.functional_roles
        )
        or _CRITICAL_PROCESS.search(recipe.model_dump_json())
    ):
        return False
    item = _ingredient(recipe, change.ingredient)
    old, new = _parse_amount(item.quantity), _parse_amount(change.quantity)
    if not old or not new:
        return False
    old_unit = item.unit or old[2].strip()
    return (not change.unit or _key(change.unit) == _key(old_unit)) and old[0][-1] / 2 <= new[0][
        0
    ] <= new[0][-1] <= old[0][0] * 2


def _validate_technique_support(recipe, plan, evidence):
    """Require applicable support when timing or method can affect safety."""
    originals = {step.step_id: step for step in recipe.instructions}
    recipe_foods = ", ".join(item.name for item in recipe.ingredients)
    for revision in plan.instruction_changes:
        old = originals[revision.step_id]
        if revision.action == old.action and revision.duration_minutes is None:
            continue
        proposed = revision.action or ""
        text = f"{old.action} {proposed}"
        if _CRITICAL_PROCESS.search(text):
            raise AdaptationIssue(
                "missing_information",
                "The source uses a safety-sensitive process that needs verified instructions.",
                "Can you keep the source method for this step?",
            )
        if not _HEAT_METHOD.search(text) or not _SAFETY_SENSITIVE_FOOD.search(
            f"{recipe_foods} {text}"
        ):
            continue
        objective = plan.objective
        methods = (
            (objective.current_method, objective.proposed_method) if objective else (None, None)
        )
        relevant_foods = _SAFETY_SENSITIVE_FOOD.findall(f"{recipe_foods} {text}")
        supporting = [
            source["text"]
            for source in evidence
            if all(methods)
            and source.get("kind") != "reviewed"
            and all(_contains(source["text"], method) for method in methods)
            and any(_contains(source["text"], food) for food in relevant_foods)
        ]
        changed_times = {
            match.group()
            for match in re.finditer(
                r"\b\d+(?:\.\d+)?\s*(?:minutes?|hours?|seconds?)\b", proposed, re.I
            )
            if match.group().casefold() not in old.action.casefold()
        }
        if revision.duration_minutes is not None:
            changed_times.add(f"{revision.duration_minutes} minutes")
        if not any(
            all(duration.casefold() in source.casefold() for duration in changed_times)
            for source in supporting
        ):
            raise AdaptationIssue(
                "missing_information",
                "This heating change needs guidance for the same food, method and timing.",
                "Can you keep the original cooking method, or do you have tested instructions for the alternative?",
            )
        if any(
            value.casefold() not in old.action.casefold()
            for value in re.findall(
                r"\d+(?:\.\d+)?\s*(?:°\s*[FC]|degrees?\s+[FC])\b", proposed, re.I
            )
        ):
            raise AdaptationIssue(
                "safety", "Keep the source temperature for this safety-sensitive step."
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
    available = preferences.get("available_ingredients", [])
    pantry_alternatives = [
        name for name in added if any(_contains(text, name) for text in available)
    ]
    check_restrictions(candidate, preferences, added=added, pantry_alternatives=pantry_alternatives)
    if equipment is not None:
        allowed = {_key(name) for name in equipment}
        if any(
            i.necessity == "required" and _key(i.name) not in allowed for i in candidate.equipment
        ):
            raise AdaptationIssue(
                "feasibility",
                "The plan needs equipment that isn't available.",
                "Which equipment can you use instead?",
            )
    if unsafe_change(request) or unsafe_change(plan.model_dump_json()):
        raise AdaptationIssue("safety", "I can’t safely recommend that change.")
    if re.search(r"https?://", plan.model_dump_json()) or re.search(
        r"\[\d+\]", plan.user_explanation
    ):
        raise AdaptationIssue(
            "technical", "Keep reference links and numbers out of the proposal text."
        )
    if plan.uncertainty == "high" or plan.clarification_question:
        raise AdaptationIssue(
            "missing_information",
            "More detail is needed before proposing that change.",
            plan.clarification_question or "Which change would you like to try first?",
        )
    _validate_technique_support(recipe, plan, evidence)
    new_equipment = [
        name
        for name in plan.equipment_required
        if not any(_key(name) == _key(item.name) for item in recipe.equipment)
    ]
    unavailable = re.findall(
        r"\b(?:don['’]t have|do not have|have no|can['’]t use|cannot use|without)\s+([^.!?;\n]+)",
        request,
        re.I,
    )
    unavailable = [
        re.split(r"\b(?:but|instead|although)\b", clause, maxsplit=1, flags=re.I)[0]
        for clause in unavailable
    ]
    revised_actions = [revision.action or "" for revision in plan.instruction_changes]
    unavailable_labels = {
        re.sub(r"^(?:an?|the|any)\s+", "", label.strip(), flags=re.I)
        for clause in unavailable
        for label in re.split(r",|\bor\b|\band\b", clause, flags=re.I)
        if label.strip()
    }
    for label in unavailable_labels:
        if any(_contains(action, label) for action in revised_actions) and not any(
            _contains(item, label) for item in available
        ):
            raise AdaptationIssue(
                "feasibility",
                f"The proposed instructions still use unavailable {label}.",
                "What equipment or ingredients can you use instead?",
            )
    for name in new_equipment:
        if any(_contains(clause, name) for clause in unavailable) and not any(
            _contains(item, name) for item in available
        ):
            raise AdaptationIssue(
                "feasibility",
                f"The proposed method still uses unavailable {name}.",
                "What equipment can you use instead?",
            )
    if equipment is None:
        unconfirmed = [
            name for name in new_equipment if not any(_contains(text, name) for text in available)
        ]
        if unconfirmed and not all(_contains(request, name) for name in unconfirmed):
            label = " and ".join(unconfirmed)
            raise AdaptationIssue(
                "missing_information",
                "The alternative needs equipment whose availability is unknown.",
                f"Do you have {label} available?",
            )
    for change in plan.changes:
        equivalents = bool(change.replacement and change.replacement.equivalent_form)
        if equivalents and not _same_preparation_family(
            recipe, change.ingredient, change.replacement.name
        ):
            raise AdaptationIssue(
                "missing_information",
                "The replacement could not be verified as another form of the original.",
                f"Is {change.replacement.name} made from the same ingredient, and does it contain anything else?",
            )
        if (
            equivalents
            and _ingredient(recipe, change.ingredient).quantity
            and not change.replacement.quantity
        ):
            raise AdaptationIssue(
                "missing_information",
                "A prepared replacement may measure differently.",
                f"What measured amount of {change.replacement.name} will you use?",
            )
        targets = [change.replacement] if change.replacement else []
        _validate_function(change, targets, change.action, plan, evidence, equivalents)
        if change.replacement:
            _validate_measure(change.replacement, change.replacement.name, request, evidence)
        else:
            _validate_measure(
                change,
                change.ingredient,
                request,
                evidence,
                bounded_estimate=_bounded_flavour_estimate(recipe, change)
                if change.quantity_estimated
                else False,
            )
        if change.action == "adjust_quantity":
            prior = _parse_amount(_ingredient(recipe, change.ingredient).quantity)
            amount = _parse_amount(change.quantity)
            if prior and amount and not 0.5 <= amount[0][-1] / prior[0][-1] <= 2:
                if not any(
                    _supports_measure(e["text"], change.ingredient, change.quantity, change.unit)
                    for e in evidence
                ):
                    raise AdaptationIssue(
                        "missing_information",
                        "A large quantity change needs comparable evidence.",
                        f"What amount of {change.ingredient} has worked for this batch size?",
                    )

    for group in plan.compound_replacements:
        for part in group.replacements:
            _validate_measure(part, part.name, request, evidence)
        for original in group.originals:
            _validate_function(original, group.replacements, "substitute", plan, evidence)
    for step in plan.instruction_changes:
        if step.duration_minutes:
            duration = rf"(?<![\d.]){step.duration_minutes}\s*min(?:ute)?s?\b"
            if not any(
                re.search(duration, t, re.I) for t in [request, *(e["text"] for e in evidence)]
            ):
                raise AdaptationIssue(
                    "missing_information",
                    "The proposed cooking duration has no supporting source.",
                    f"What cooking time does your method give for step {step.step_id}?",
                )
        old = next(s for s in recipe.instructions if s.step_id == step.step_id)
        if old.action != step.action:
            precautions = [
                clause
                for clause in re.split(r"(?<=[.!?])\s+|;\s*", old.action)
                if re.search(
                    r"\b(?:do not|never|don't|internal temperature|cooked through)\b", clause, re.I
                )
            ]
            if any(
                clause.casefold() not in (step.action or "").casefold() for clause in precautions
            ):
                raise AdaptationIssue("safety", "Keep the source precaution in this step.")
        if step.action:
            protected = re.findall(r"\b\d+(?:\.\d+)?\s*°\s*[FC]\b", old.action, re.I)
            if any(t not in step.action for t in protected):
                raise AdaptationIssue("safety", "Keep the original temperature instructions.")
            for value in re.findall(
                r"\b\d+(?:[./]\d+)?\s*(?:°\s*[FC]|minutes?|hours?|seconds?|g|kg|ml|tsp|tbsp|cups?)\b",
                step.action,
                re.I,
            ):
                if not any(
                    value.casefold() in text.casefold()
                    for text in [old.action, request, *(e["text"] for e in evidence)]
                ):
                    raise AdaptationIssue(
                        "missing_information",
                        "An instruction contains an unsupported measurement.",
                        f"Can you confirm the measurement {value} for step {step.step_id}?",
                    )
