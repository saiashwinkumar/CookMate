"""Dispatch and order supported operations after recipe-specific checks."""

from inspect import signature
from typing import get_args

from cookmate_schema import StructuredRecipe
from src.schemas.modifications import (
    AdjustQuantity,
    Modification,
    ModificationPlan,
    RemoveIngredient,
    ScaleServings,
    SubstituteIngredient,
    UpdateQuantity,
)
from src.schemas.review import AgentDecision
from src.tools.amounts import _format_amount, _parse_amount, _servings
from src.tools.edits import (
    _quantity_tool,
    _scale_tool,
    adjust_quantity,
    remove_optional_ingredient,
    substitute_ingredient,
)
from src.tools.ingredients import _ingredient
from src.utils.text import _key

# Derive each allowed name from its Pydantic Literal. Other model operations are planning only.
TOOL_REGISTRY = {
    get_args(schema.model_fields["operation"].annotation)[0]: function
    for schema, function in [
        (ScaleServings, _scale_tool),
        (RemoveIngredient, remove_optional_ingredient),
        (SubstituteIngredient, substitute_ingredient),
        (UpdateQuantity, _quantity_tool),
        (AdjustQuantity, adjust_quantity),
    ]
}


def _tool_arguments(edit):
    return edit.model_dump(exclude={"operation"}, exclude_none=True)


def _registered_tool(edit):
    tool = TOOL_REGISTRY.get(edit.operation)
    if not callable(tool):
        raise ValueError(f"Unsupported operation '{edit.operation}'. No tool is registered.")
    try:
        signature(tool).bind(None, **_tool_arguments(edit))
    except TypeError as exc:
        raise ValueError(f"Invalid arguments for '{edit.operation}': {exc}") from exc
    return tool


def _resolve_plan_target(recipe, name, replacements):
    """Return the execution name and the existing ingredient behind a replacement chain."""
    original = name
    seen = set()
    while _key(name) in replacements:
        key = _key(name)
        if key in seen:
            raise ValueError("Circular substitutions cannot be executed.")
        seen.add(key)
        name = replacements[key].original
    item = _ingredient(recipe, name)
    return (replacements[_key(original)].replacement if seen else item.name), item


def _check_measurement(item, edit):
    current = _parse_amount(item.quantity)
    if isinstance(edit, AdjustQuantity):
        if not current:
            raise ValueError(f"{item.name} has no measured starting quantity.")
        return
    parsed = _parse_amount(edit.quantity)
    if not parsed:
        raise ValueError(f"Specify a positive amount for {item.name}.")
    unit = item.unit or (current[2].strip() if current else "")
    supplied = edit.unit or parsed[2].strip()
    if edit.unit and parsed[2].strip():
        raise ValueError(f"Provide one unit for {item.name}.")
    if supplied and supplied != unit and unit and min(len(unit), len(supplied)) > 1:
        # Singular and plural spellings of the same label do not require conversion.
        if supplied + "s" == unit or unit + "s" == supplied:
            edit.unit = unit
            edit.quantity = _format_amount((parsed[0], parsed[1], ""))
            supplied = unit
    if supplied and supplied != unit and (unit or current):
        raise ValueError(f"Cannot change the unit of {item.name} from {unit!r} to {supplied!r}.")
    if not current and not unit and not edit.unit:
        raise ValueError(f"Specify the final quantity and unit for {item.name}.")


def validate_plan(
    recipe: StructuredRecipe, plan: ModificationPlan | AgentDecision | dict
) -> list[Modification]:
    """Return ordered Pydantic operations. No recipe tool runs during this check."""
    recipe = StructuredRecipe.from_recipe(recipe)
    if hasattr(plan, "as_plan"):
        if plan.requires_clarification:
            raise ValueError("Unresolved clarification.")
        if plan.intent != "modify_recipe":
            raise ValueError("Only a modification decision can execute tools.")
        plan = plan.as_plan()
    data = plan.model_dump(warnings=False) if hasattr(plan, "model_dump") else plan
    checked = ModificationPlan.model_validate(data)
    if checked.requires_clarification:
        raise ValueError(checked.clarification_question)
    edits = checked.modifications
    for edit in edits:
        _registered_tool(edit)

    # Build a name table before resolving targets, so a user may name a future replacement first.
    existing = {_key(name) for item in recipe.ingredients for name in [item.name, *item.aliases]}
    replacements, producers = {}, {}
    scale = None
    for i, edit in enumerate(edits):
        if isinstance(edit, ScaleServings):
            if scale is not None:
                raise ValueError("Duplicate serving adjustment.")
            scale = i
            if edit.base_servings is None:
                _servings(recipe.recipe.servings)
            elif recipe.recipe.servings:
                try:
                    baseline = _servings(recipe.recipe.servings)
                except ValueError:
                    pass  # A user may supply a baseline for an ambiguous source count.
                else:
                    if edit.base_servings != baseline:
                        raise ValueError("The starting servings conflict with the current recipe.")
        if isinstance(edit, SubstituteIngredient):
            key = _key(edit.replacement)
            if key in existing or key in producers:
                raise ValueError(f"Duplicate or existing replacement '{edit.replacement}'.")
            replacements[key], producers[key] = edit, i

    # Each entry records the operations that must finish before this one.
    requires = [set() for _ in edits]
    quantities, removals, renames = {}, {}, {}
    for i, edit in enumerate(edits):
        if scale is not None and i != scale:
            requires[i].add(scale)
        if not isinstance(
            edit, (RemoveIngredient, SubstituteIngredient, UpdateQuantity, AdjustQuantity)
        ):
            continue
        field = "original" if isinstance(edit, SubstituteIngredient) else "ingredient"
        name, item = _resolve_plan_target(recipe, getattr(edit, field), replacements)
        edits[i] = edit = edit.model_copy(update={field: name})
        key, root = _key(name), _key(item.name)
        if key in producers:
            requires[i].add(producers[key])
        if isinstance(edit, RemoveIngredient):
            if root in removals:
                raise ValueError(f"Duplicate removal of {name}.")
            if key in producers or root in quantities or root in renames:
                raise ValueError(f"Cannot both remove and change {item.name}.")
            if item.optionality is not True:
                raise ValueError(f"{name} is not explicitly optional.")
            removals[root] = i
        elif root in removals:
            raise ValueError(f"Cannot both remove and change {item.name}.")
        elif isinstance(edit, SubstituteIngredient):
            if key in renames:
                raise ValueError(f"Conflicting replacements for {name}.")
            renames[key] = i
        else:
            if root in quantities:
                other = edits[quantities[root]]
                if type(other) is not type(edit):
                    raise ValueError(
                        f"Choose an absolute amount or a relative adjustment for {item.name}."
                    )
                cause = "Duplicate" if other == edit else "Conflicting"
                raise ValueError(f"{cause} quantity changes for {item.name}.")
            _check_measurement(item, edit)
            quantities[root] = i

    # A quantity targeting an old name must be applied before that name disappears.
    for i in quantities.values():
        key = _key(edits[i].ingredient)
        if key in renames:
            requires[renames[key]].add(i)

    # Stable topological order. Among independent, ready edits prefer the original request order.
    done, ordered = set(), []
    while len(done) < len(edits):
        index = next((i for i, deps in enumerate(requires) if i not in done and deps <= done), None)
        if index is None:
            raise ValueError("Circular operation dependencies.")
        ordered.append(edits[index])
        done.add(index)
    return ordered
