"""Copy-on-edit recipe changes and comparison."""

import re
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from graphlib import TopologicalSorter

from cookmate_schema import RecipeEquipment, RecipeIngredient, StructuredRecipe
from src.schemas.modifications import AdaptationDecision, AdjustQuantity
from src.tools.amounts import _format_amount, _parse_amount, _servings
from src.tools.ingredients import (
    _ingredient,
    _lookup,
    _mentions,
    _name_index,
    get_affected_steps,
)
from src.tools.validation import AdaptationIssue, ScalingReviewRequired, _validated_change
from src.utils.text import _key, _numeric_text, _words


def _scale_instruction_measures(text, recipe, factor):
    """Scale explicit ingredient measures; leave times, temperatures and equipment sizes alone."""
    index = _name_index(recipe)
    number = r'(?:\d+ \d+/\d+|\d+/\d+|\d*[¼½¾⅓⅔⅛⅜⅝⅞⅕⅖⅗⅘⅙⅚]|\d+(?:\.\d+)?)'
    pattern = re.compile(rf'({number}(?:\s*(?:to|[-–])\s*{number})?)\s*(cups?|tablespoons?|teaspoons?|tbsp|tsp|grams?|kilograms?|kg|g|milliliters?|ml|liters?|l)\b', re.I)
    original = text
    def replace(match):
        following = re.split(r'[.;,]', original[match.end():match.end()+90])[0]
        if re.match(r'\s*(?:capacity|bowl|pot|pan|jar|container|vessel|mould|mold)\b', following, re.I):
            return match.group(0)
        positions = _mentions(index, following)
        if not positions or any(recipe.ingredients[pos].scaling != 'linear' for pos in positions):
            return match.group(0)
        amount = _parse_amount(re.sub(r'\s+to\s+', '–', match.group(1)))
        return _format_amount(amount, factor) + ' ' + match.group(2) if amount else match.group(0)
    return pattern.sub(replace, original)


def scale_servings(recipe: StructuredRecipe, target_servings: int | str) -> StructuredRecipe:
    """Scale measurable amounts linearly. Never guess a baseline for missing or ranged servings."""
    recipe = StructuredRecipe.from_recipe(recipe)
    start = _servings(recipe.recipe.servings)
    target = _servings(target_servings)
    changed = recipe.model_copy(deep=True)
    if target != start:
        changed.recipe.servings = str(target)
        factor = Fraction(target, start)
        damped = [item.name for item in changed.ingredients if item.scaling == 'damped']
        if damped:
            raise ScalingReviewRequired('This source uses special scaling for ' + ', '.join(damped[:3]) +
                             '. Its scaling formula is not supplied. Use the original ' + str(start) +
                             ' servings to cook with the source quantities.')
        for item in changed.ingredients:
            if item.scaling == 'fixed':
                continue
            parsed = _parse_amount(item.quantity)
            if parsed:
                item.quantity = _format_amount(parsed, factor)
        for step in changed.instructions:
            step.action = _scale_instruction_measures(step.action, recipe, factor)
            for field in ("monitoring_checks", "conditional_corrections", "tips"):
                setattr(step, field, [_scale_instruction_measures(text, recipe, factor)
                                      for text in getattr(step, field)])
    return _validated_change(changed)


def update_ingredient_quantity(
    recipe: StructuredRecipe,
    ingredient: str | int | RecipeIngredient,
    quantity: str | int | float | Decimal | Fraction,
) -> StructuredRecipe:
    """Change an amount in its current unit. Never reinterpret one unit as another."""
    changed = StructuredRecipe.from_recipe(recipe).model_copy(deep=True)
    item = _ingredient(changed, ingredient)
    if isinstance(quantity, bool) or not isinstance(quantity, (str, int, float, Decimal, Fraction)):
        raise ValueError("Supply a positive number or range.")
    text = str(quantity).strip()
    parsed = _parse_amount(text)
    if not parsed:
        raise ValueError("Supply a single positive amount or range.")

    previous = _parse_amount(item.quantity)
    suffix = previous[2] if previous else ""
    unit = item.unit or suffix.strip()
    requested = parsed[2].strip()
    if requested and requested != unit:
        raise ValueError(f"Expected the existing unit {unit!r}. Conversion requires separate data.")
    if item.quantity and not previous and any(c.isnumeric() for c in _numeric_text(item.quantity)):
        raise ValueError("Resolve the compound quantity before replacing it.")
    item.quantity = _format_amount((parsed[0], parsed[1], suffix))
    return _validated_change(changed)


def remove_optional_ingredient(
    recipe: StructuredRecipe, ingredient: str | int | RecipeIngredient
) -> StructuredRecipe:
    """Omit one optional item. Preserve mixed instructions and flag unresolved references."""
    changed = StructuredRecipe.from_recipe(recipe).model_copy(deep=True)
    item = _ingredient(changed, ingredient)
    if item.optionality is not True:
        raise ValueError(f"{item.name} is not explicitly optional.")

    impact = get_affected_steps(changed, item)
    index = _name_index(changed)
    pos = next(n for n, obj in enumerate(changed.ingredients) if obj is item)
    review = list(impact["review_step_ids"])
    for step in list(changed.instructions):
        if step.step_id not in impact["direct_step_ids"]:
            continue
        if step.ingredient_ids is not None:
            step.ingredient_ids = [ref for ref in step.ingredient_ids if ref != item.ingredient_id]
        if step.ingredient_ids:
            # Only trim a final list member. A separate verb needs a full rewrite.
            names = "|".join(re.escape(n) for n in [item.name, *item.aliases])
            revised = re.sub(
                rf"\s+and\s+(?:the\s+)?(?:{names})(?=[,.!;]|$)", "", step.action, flags=re.I
            )
            if revised != step.action and pos not in _mentions(index, revised):
                step.action = revised
                continue
        # A shared or unrecognised action needs review even after unlinking its ingredient.
        match = re.fullmatch(
            r"(?:garnish with|add|sprinkle with) (?:the )?(.+?)(?: if using)?( and serve| serve)?",
            " ".join(_words(step.action)),
        )
        if step.ingredient_ids or not match or _lookup(index, _words(match[1])) != {pos}:
            review.append(step.step_id)
            continue
        if match[2]:
            step.action = "Serve."
        else:
            _bypass(changed, step)

    changed.ingredients.remove(item)
    if review or impact["recipe_wide_conditions"]:
        locations = [f"step {n}" for n in review]
        if impact["recipe_wide_conditions"]:
            locations.append("recipe-wide conditions")
        changed.recipe.remarks.append(
            f"Review omission of {item.name} in {', '.join(locations)}. Skip this ingredient there."
        )
    return _validated_change(changed)


def adjust_quantity(
    recipe: StructuredRecipe, ingredient: str, factor: str | float
) -> StructuredRecipe:
    """Multiply the quantity at this point in the plan, preserving ranges and units."""
    edit = AdjustQuantity(operation="adjust_quantity", ingredient=ingredient, factor=factor)
    changed = StructuredRecipe.from_recipe(recipe).model_copy(deep=True)
    item = _ingredient(changed, edit.ingredient)
    amount = _parse_amount(item.quantity)
    if not amount:
        raise ValueError(f"{item.name} has no measured starting quantity.")
    item.quantity = _format_amount(amount, Fraction(edit.factor))
    return _validated_change(changed)


def _scale_tool(recipe, target_servings, base_servings=None):
    if base_servings is not None:
        recipe = recipe.model_copy(deep=True)
        recipe.recipe.servings = str(base_servings)
    return scale_servings(recipe, target_servings)


def _quantity_tool(recipe, ingredient, quantity, unit=None):
    item = _ingredient(recipe, ingredient)
    # Allow a missing measurement to be supplied explicitly. Do not convert existing units.
    if unit and not item.unit and not _parse_amount(item.quantity):
        recipe = recipe.model_copy(deep=True)
        _ingredient(recipe, ingredient).unit = unit
    return update_ingredient_quantity(recipe, ingredient, " ".join(filter(None, [quantity, unit])))


def substitute_ingredient(
    recipe: StructuredRecipe, original: str, replacement: str
) -> StructuredRecipe:
    """Propose a one-for-one replacement in directly linked steps and conditions."""
    # An explicit one-for-one proposal. Never invent a conversion ratio or a new process.
    changed = recipe.model_copy(deep=True)
    item = _ingredient(changed, original)
    if any(
        _key(replacement) == _key(name)
        for i in changed.ingredients
        for name in [i.name, *i.aliases]
    ):
        raise ValueError("The proposed replacement already exists in the recipe.")
    impact = get_affected_steps(changed, item)
    old = item.name
    names = sorted([old, *item.aliases], key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)", re.I)

    def replace_name(text):
        return pattern.sub(lambda _: replacement, text) if text else text

    changed.recipe.name = replace_name(changed.recipe.name)
    changed.recipe.description = replace_name(changed.recipe.description)
    for step in changed.instructions:
        if step.step_id in impact["direct_step_ids"]:
            step.action = replace_name(step.action)
            if step.title:
                step.title = replace_name(step.title)
            for field in ("monitoring_checks", "conditional_corrections", "tips"):
                setattr(step, field, [replace_name(text) for text in getattr(step, field)])
    for condition in changed.cooking_conditions:
        if condition.step_id is None or condition.step_id in impact["direct_step_ids"]:
            condition.completion_indicator = replace_name(condition.completion_indicator)

    item.name, item.aliases = replacement, []
    return _validated_change(changed)


def _substitution_notes(recipe, original, replacement):
    item = _ingredient(recipe, original)
    impact = get_affected_steps(recipe, item)
    review = sorted(set(impact["affected_step_ids"] + impact["review_step_ids"]))
    return [
        f"{item.name} → {replacement} is a one-for-one substitution. Review the final quantity, unit and preparation. "
        f"Check the wording in steps {review}."
    ]


def compare_recipes(original_recipe: StructuredRecipe, modified_recipe: StructuredRecipe) -> dict:
    """Return changed fields only. A missing record has value None on that side."""
    before = StructuredRecipe.from_recipe(original_recipe).model_dump()
    after = StructuredRecipe.from_recipe(modified_recipe).model_dump()

    def fields(old, new):
        return {
            key: {"before": value, "after": new[key]}
            for key, value in old.items()
            if value != new[key]
        }

    def group(rows, key):
        groups = defaultdict(list)
        for row in rows:
            groups[row[key]].append(row)
        return groups

    changes = {}
    for section in ("recipe", "metadata"):
        delta = fields(before[section], after[section])
        if delta:
            changes[section] = delta

    # Match by name or step ID so deleting an item doesn't shift all later rows.
    for section, key in (
        ("ingredients", "name"),
        ("equipment", "name"),
        ("instructions", "step_id"),
        ("cooking_conditions", "step_id"),
    ):
        old = group(before[section], key)
        new = group(after[section], key)
        delta = {}
        for label in dict.fromkeys([*old, *new]):
            left, right = old[label], new[label]
            if left == right:
                continue
            if len(left) == len(right) == 1:
                delta[label] = fields(left[0], right[0])
            else:
                # Keep repeated names and multiple conditions for the same step.
                delta[label] = {"before": left or None, "after": right or None}
        if delta:
            changes[section] = delta
    return changes


def _bypass(recipe, step) -> None:
    """Retain all prerequisites, including at joins, when deleting a step."""
    for child in recipe.instructions:
        if step.step_id in child.dependencies:
            child.dependencies = list(
                dict.fromkeys(
                    parent
                    for dep in child.dependencies
                    for parent in (step.dependencies if dep == step.step_id else [dep])
                )
            )
    recipe.instructions.remove(step)
    recipe.cooking_conditions = [c for c in recipe.cooking_conditions if c.step_id != step.step_id]


def scheduled_minutes(recipe: StructuredRecipe) -> int | None:
    """Elapsed minutes along the longest dependency path, if every duration is known."""
    steps = {s.step_id: s for s in recipe.instructions}
    finish = {}
    for sid in TopologicalSorter({k: v.dependencies for k, v in steps.items()}).static_order():
        step = steps[sid]
        match = re.fullmatch(r"(\d+)\s*(min(?:ute)?s?|hours?|hr?s?)", step.duration or "", re.I)
        if not match:
            return None
        minutes = int(match[1]) * (60 if match[2].lower().startswith("h") else 1)
        finish[sid] = minutes + max((finish[p] for p in step.dependencies), default=0)
    return max(finish.values(), default=None)


class StaleIngredientReference(ValueError):
    def __init__(self, step_id: int):
        self.step_id = step_id
        super().__init__(f"Step {step_id} still mentions an unavailable ingredient.")


def _independent_prep(recipe, first, second) -> bool:
    """Only simple prep on separate, explicitly linked ingredients is reorderable."""
    pattern = r"^(?:chop|slice|dice|mince|grate|peel|rinse|wash|measure|trim)\b[^.;]*\.?$"
    ids = {first.step_id, second.step_id}
    return bool(
        first.ingredient_ids
        and second.ingredient_ids
        and not set(first.ingredient_ids).intersection(second.ingredient_ids)
        and all(
            re.fullmatch(pattern, step.action, re.I)
            and not re.search(
                r"\b(?:and|then|after|before|until|hot|heat|cooked|raw|chicken|poultry|meat|fish)\b",
                step.action,
                re.I,
            )
            for step in (first, second)
        )
        and not any(c.step_id in ids for c in recipe.cooking_conditions)
    )


def _prerequisites(recipe) -> dict[int, set[int]]:
    dependencies = {step.step_id: step.dependencies for step in recipe.instructions}
    prerequisites = {}
    for step_id in TopologicalSorter(dependencies).static_order():
        prerequisites[step_id] = set(dependencies[step_id]).union(
            *(prerequisites[parent] for parent in dependencies[step_id])
        )
    return prerequisites


def _preserve_downstream_dependencies(before, after) -> None:
    """Removing a prep edge must not release later tasks before their inputs are ready."""
    previous = _prerequisites(before)
    revised = _prerequisites(after)
    old_steps = {step.step_id: step for step in before.instructions}
    for child, ancestors in revised.items():
        for parent in (previous[child] & revised.keys()) - ancestors:
            if not _independent_prep(before, old_steps[parent], old_steps[child]):
                raise AdaptationIssue(
                    "technical", f"Step {child} still needs step {parent} before it can start."
                )


def adapt_recipe(recipe: StructuredRecipe, plan: AdaptationDecision) -> StructuredRecipe:
    """Stage a complete revision on a copy. Never apply a partial plan to the source."""
    if plan.recommended_action in {
        "decline_modification",
        "request_clarification",
        "suggest_alternative_recipe",
    }:
        raise ValueError("Only concrete adaptations can be staged.")
    changed = recipe.model_copy(deep=True)
    steps = {s.step_id: s for s in changed.instructions}
    revisions = {r.step_id: r for r in plan.instruction_changes}
    if len(revisions) != len(plan.instruction_changes) or not revisions.keys() <= steps.keys():
        raise ValueError("Use each existing step ID at most once.")
    if not steps:
        raise ValueError("The recipe has no instructions to adapt.")
    next_id = max((i.ingredient_id or 0 for i in recipe.ingredients), default=0) + 1
    targeted, removed, must_use = set(), set(), set()
    old_index = _name_index(recipe)
    timed_change = False
    reordered = False
    original_steps = {item.step_id: item for item in recipe.instructions}
    removed_equipment = {_key(name) for name in plan.equipment_removed}
    required_equipment = {_key(name) for name in plan.equipment_required}
    if removed_equipment & required_equipment:
        raise AdaptationIssue(
            "technical", "A piece of equipment cannot be both removed and required."
        )

    def remove_original(before):
        pos = recipe.ingredients.index(before)
        if pos in targeted:
            raise ValueError(f"Conflicting changes for {before.name}.")
        targeted.add(pos)
        removed.add(pos)
        item = _ingredient(changed, before.name)
        changed.ingredients.remove(item)
        impact = get_affected_steps(recipe, before)
        direct = set(impact["direct_step_ids"] + impact["review_step_ids"])
        for sid in direct:
            step = steps[sid]
            if step.ingredient_ids is not None:
                step.ingredient_ids = [i for i in step.ingredient_ids if i != item.ingredient_id]
        return direct

    def add_replacement(part):
        nonlocal next_id
        matches = [item for item in changed.ingredients if _key(item.name) == _key(part.name)]
        if part.use_existing:
            if len(matches) != 1 or not part.quantity:
                raise AdaptationIssue(
                    "missing_information",
                    f"Using existing {part.name} requires its final total.",
                    f"What total amount of {part.name} should this batch use?",
                )
            item = matches[0]
            before = _ingredient(recipe, item.name)
            pos = recipe.ingredients.index(before)
            if pos in targeted:
                raise ValueError(f"Conflicting changes for {item.name}.")
            targeted.add(pos)
            impact = get_affected_steps(recipe, before)
            direct = set(impact["direct_step_ids"] + impact["review_step_ids"])
            if direct - revisions.keys():
                raise ValueError(
                    f"Allocate the updated total of {item.name} in all affected steps."
                )
            if part.unit and item.unit and _key(part.unit) != _key(item.unit):
                raise ValueError("Use the original unit for the existing replacement ingredient.")
            item.quantity = part.quantity
            item.unit = part.unit or item.unit
            if part.preparation:
                item.preparation_state = part.preparation
        else:
            if matches:
                raise ValueError(f"{part.name} is already in the recipe. Give one combined total.")
            changed.ingredients.append(
                RecipeIngredient(
                    ingredient_id=next_id,
                    name=part.name,
                    quantity=part.quantity,
                    unit=part.unit,
                    preparation_state=part.preparation,
                    optionality=None,
                )
            )
            next_id += 1
        must_use.add(_key(part.name))

    for group in plan.compound_replacements:
        direct = set()
        for original in group.originals:
            direct.update(remove_original(_ingredient(recipe, original.ingredient)))
        if direct - revisions.keys():
            raise StaleIngredientReference(min(direct - revisions.keys()))
        for part in group.replacements:
            add_replacement(part)

    for edit in plan.changes:
        if edit.action == "add_ingredient":
            item = RecipeIngredient(
                ingredient_id=next_id,
                name=edit.ingredient,
                quantity=edit.quantity,
                unit=edit.unit,
                preparation_state=edit.preparation,
                optionality=None,
            )
            next_id += 1
            changed.ingredients.append(item)
            must_use.add(_key(item.name))
            continue
        before = _ingredient(recipe, edit.ingredient)
        pos = recipe.ingredients.index(before)
        if edit.action == "omit" or (edit.replacement and edit.replacement.use_existing):
            direct = remove_original(before)
            if edit.replacement:
                if direct - revisions.keys():
                    raise StaleIngredientReference(min(direct - revisions.keys()))
                add_replacement(edit.replacement)
            continue
        if pos in targeted:
            raise ValueError(f"Conflicting changes for {before.name}.")
        targeted.add(pos)
        item = _ingredient(changed, before.name)
        impact = get_affected_steps(recipe, before)
        direct = set(impact["direct_step_ids"] + impact["review_step_ids"])
        if edit.action == "substitute":
            replacement = edit.replacement
            removed.add(pos)
            item.name, item.aliases = replacement.name, []
            item.quantity, item.unit = replacement.quantity, replacement.unit
            item.preparation_state = replacement.preparation
            must_use.add(_key(item.name))
            if not direct <= revisions.keys():
                raise StaleIngredientReference(min(direct - revisions.keys()))
        elif edit.action == "modify_preparation":
            if not direct.intersection(revisions):
                raise ValueError("Show how the new preparation changes the instructions.")
            item.preparation_state = edit.preparation
        elif edit.action == "adjust_quantity":
            prior = _parse_amount(item.quantity)
            unit = item.unit or (prior[2].strip() if prior else None)
            if edit.unit and unit and _key(edit.unit) != _key(unit):
                raise ValueError("An amount adjustment must use the current unit.")
            item.quantity, item.unit = edit.quantity, edit.unit or unit
    names = [_key(i.name) for i in changed.ingredients]
    if len(names) != len(set(names)):
        raise ValueError("Combine duplicate ingredient changes before approval.")

    for name in plan.equipment_removed:
        matches = [i for i in changed.equipment if _key(i.name) == _key(name)]
        if len(matches) != 1:
            raise ValueError("The equipment to remove is not in this recipe.")
        changed.equipment.remove(matches[0])
    for name in plan.equipment_required:
        existing = next((item for item in changed.equipment if _key(item.name) == _key(name)), None)
        if existing is None:
            changed.equipment.append(RecipeEquipment(name=name, necessity="required"))
        else:
            existing.necessity = "required"

    index = _name_index(changed)
    deleted = []
    for sid, rev in revisions.items():
        step = steps[sid]
        if rev.action is None or re.match(
            r"^(?:omit|skip|remove|delete) (?:this )?step\b", rev.action, re.I
        ):
            if (
                step.ingredient_ids
                or not removed
                or not any(
                    sid in get_affected_steps(recipe, recipe.ingredients[p])["direct_step_ids"]
                    for p in removed
                )
            ):
                raise ValueError(f"Step {sid} still has work to do. Rewrite it instead.")
            if any(c.step_id == sid and c.temperature for c in recipe.cooking_conditions):
                raise AdaptationIssue("safety", "A temperature-controlled step cannot be dropped.")
            deleted.append(step)
            continue
        if rev.dependencies is not None and rev.dependencies != step.dependencies:
            removed_dependencies = set(step.dependencies) - set(rev.dependencies)
            if removed_dependencies and (
                rev.action != original_steps[sid].action
                or not all(
                    _independent_prep(recipe, original_steps[sid], original_steps[parent])
                    for parent in removed_dependencies
                )
            ):
                raise AdaptationIssue(
                    "feasibility",
                    "Keep prerequisites for dependent or unverified work.",
                    "Which preparation tasks can you do separately?",
                )
            step.dependencies = rev.dependencies.copy()
            timed_change = reordered = True
        if rev.duration_minutes is not None:
            step.duration = f"{rev.duration_minutes} minutes"
            timed_change = True
        step.action = rev.action
        mentions = _mentions(index, step.action)
        linked = [changed.ingredients[p] for p in sorted(mentions)]
        for name in rev.uses:
            target = _ingredient(changed, name)
            if target not in linked:
                raise ValueError(f"Step {sid} must describe how to use {name}.")
        if step.ingredient_ids is not None and linked:
            explicitly_replaced = {
                recipe.ingredients[pos].ingredient_id
                for pos in _mentions(old_index, original_steps[sid].action)
            } - {item.ingredient_id for item in linked}
            still_used_in_conditions = {
                changed.ingredients[pos].ingredient_id
                for condition in changed.cooking_conditions
                if condition.step_id == sid
                for pos in _mentions(index, condition.completion_indicator)
            }
            step.ingredient_ids = [
                key
                for key in step.ingredient_ids
                if key not in explicitly_replaced or key in still_used_in_conditions
            ]
        for item in linked:
            must_use.discard(_key(item.name))
            if (
                item.ingredient_id
                and step.ingredient_ids is not None
                and item.ingredient_id not in step.ingredient_ids
            ):
                step.ingredient_ids.append(item.ingredient_id)
    if must_use:
        raise ValueError("Specify where to use " + ", ".join(sorted(must_use)) + ".")
    for step in deleted:
        _bypass(changed, step)
    if not changed.instructions:
        raise ValueError("At least one cooking step must remain.")
    replacement_names = [edit.replacement.name for edit in plan.changes if edit.replacement] + [
        part.name for group in plan.compound_replacements for part in group.replacements
    ]
    for step in changed.instructions:
        # A replacement can share a word with the old name. Check remaining text.
        text = step.action
        for name in replacement_names:
            text = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", "", text, flags=re.I)
        if removed & _mentions(old_index, text):
            raise StaleIngredientReference(step.step_id)
        if any(_key(name) in _key(step.action) for name in plan.equipment_removed):
            raise ValueError("Instructions still require unavailable equipment.")
    if any(
        removed & _mentions(old_index, c.completion_indicator) for c in changed.cooking_conditions
    ):
        raise ValueError("A cooking condition still requires the original ingredient.")
    if plan.recommended_action == "suggest_variation":
        changed.recipe.name = plan.variation_name
    changed = _validated_change(changed)
    if reordered:
        _preserve_downstream_dependencies(recipe, changed)
    if timed_change or deleted or plan.recommended_action == "modify_technique":
        minutes = scheduled_minutes(changed)
        changed.recipe.cooking_time = f"{minutes} minutes" if minutes else None
        changed.recipe.remarks = [
            r
            for r in changed.recipe.remarks
            if not re.match(r"(?:(?:total|cooking|cook) )?time\s*:", r, re.I)
        ]
    if changed == recipe:
        raise ValueError("This plan does not change the recipe.")
    return changed
