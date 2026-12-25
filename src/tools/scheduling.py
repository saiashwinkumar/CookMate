"""Read-only guidance for an approved snapshot. Eligibility belongs to CookingSession."""

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

from cookmate_schema import StructuredRecipe
from src.schemas.cooking import CookingSession
from src.tools.consistency import _DURATION, _INTERMEDIATES, _minutes, step_has_measure
from src.tools.ingredients import _name_index, _step_mentions
from src.utils.text import _numeric_text

_WAIT = re.compile(r"\b(rest|soak|chill|marinate|refrigerate|cool|rise|proof|stand|wait)\b")
_ATTENTION = re.compile(
    r"\b(heat|preheat|hot|oil|flame|fire|stove|burner|fry\w*|fried|saut\w*|sear|roast|"
    r"boil\w*|simmer|bake|cook|steam|grill|toast|stir\w*|whisk\w*|turn\w*|watch|immediately|constantly)\b"
)
_PREP = re.compile(
    r"^(?:wash|rinse|peel|slice|chop|dice|grate|mince|measure|weigh|trim|sift|shred)\b"
)
_TOOLS = re.compile(
    r"\b(?:pan|bowl|pot|skillet|wok|tray|processor|blender|mixer|knife|board|oven|stove|burner|sieve|grater|whisk|saucepan)\b"
)
_HEAT = re.compile(
    r"\b(?:heat|preheat|warm|bring)\b[^.]*\b(?:oil|fat|butter|ghee|pan|skillet|wok|griddle)\b"
)
_USE = re.compile(r"\b(?:add|fry|sear|pour|saut\w*|drop|dip|cook|brown|toast|place)\b")


@dataclass(frozen=True)
class StepGuide:
    position: int
    stage: int
    label: str
    action: str
    details: tuple[str, ...]
    equipment: frozenset[str]
    ingredients: frozenset[int]
    seconds: float | None
    passive: bool
    prep: bool
    preheat: bool


def _stage(text: str, previous: str) -> str:
    if re.match(r"^(serve|plate|garnish|drizzle|scatter)\b", text):
        return "Finish and serve"
    if re.search(r"\b(shape|roll out|form into|coat|bread the)\b", text):
        return "Shape and coat"
    if re.search(r"\b(deep[- ]fr\w+|hot oil|fry until golden)\b", text):
        return "Fry"
    if re.match(r"^(mix|blend|combine|grind|whisk|beat|knead|make|prepare|add)\b", text):
        if component := re.search(rf"\b({_INTERMEDIATES})\b", text):
            return "Prepare the " + component[1]
    if re.match(r"^(add|stir|fold|turn|continue|then|remove|drain|season)\b", text) and previous:
        return previous
    if _PREP.search(text) or re.match(r"^(mash|crush|boil .* and mash)", text):
        return "Prepare ingredients"
    if _WAIT.search(text) and not _ATTENTION.search(text):
        return "Let it " + _WAIT.search(text)[1]
    if method := re.match(r"^(roast|bake|grill|steam|simmer|boil|fry|sauté|assemble)\b", text):
        return method[1].capitalize()
    if re.match(r"^(brown|fry|sauté|sear|toast)\b", text) or _ATTENTION.search(text):
        return "Cook on the stove"
    return (
        "Combine ingredients"
        if re.match(r"^(mix|blend|combine|whisk|beat)", text)
        else "Prepare ingredients"
    )


def _duration(text: str | None) -> float | None:
    match = _DURATION.fullmatch(_numeric_text(text or ""))
    if match:
        try:
            return float(_minutes(match)[1] * 60)
        except (ValueError, TypeError, ZeroDivisionError):
            pass
    return None


@lru_cache(maxsize=64)
def _guides(snapshot: str, version: int) -> dict[int, StepGuide]:
    """Compile concise source-grounded cards once per approved recipe version."""
    recipe = StructuredRecipe.model_validate_json(snapshot)
    mentions = _step_mentions(recipe, _name_index(recipe))
    links = {
        step.step_id: frozenset(mentions[step.step_id])
        | {
            i
            for i, item in enumerate(recipe.ingredients)
            if item.ingredient_id in (step.ingredient_ids or [])
        }
        for step in recipe.instructions
    }
    uses = Counter(i for refs in links.values() for i in refs)
    guides = {}
    stage, last = 0, ""
    for position, step in enumerate(recipe.instructions, 1):
        sid, text = step.step_id, step.action.casefold()
        label = _stage(text, last)
        # A mixing step often names the result only in the next instruction.
        if label == "Combine ingredients" and position < len(recipe.instructions):
            following = recipe.instructions[position]
            result = _stage(following.action.casefold(), label)
            if sid in following.dependencies and result.startswith("Prepare the "):
                label = result
        stage += int(label != last)
        last = label
        tools = set(_TOOLS.findall(text))
        tools.update(e.name.casefold() for e in recipe.equipment if e.name.casefold() in text)
        details = []
        if step.duration and step.duration.casefold() not in text:
            details.append(step.duration)
        for condition in recipe.cooking_conditions:
            if condition.step_id == sid:
                for value in (
                    condition.flame_intensity,
                    condition.temperature,
                    condition.completion_indicator,
                ):
                    if value and value.casefold() not in text:
                        details.append(
                            f"{value} heat" if value == condition.flame_intensity else value
                        )
        for i in sorted(links[sid]):
            item = recipe.ingredients[i]
            # A batch quantity for a divided ingredient is not a step quantity.
            if (
                item.quantity
                and (uses[i] == 1 or not any(i in links[j] for j in guides))
                and not step_has_measure(recipe, step, item)
                and not (
                    not any(ch.isdigit() for ch in item.quantity)
                    and item.quantity.casefold() in text
                )
                and not re.search(r"\b(?:some|half|divided|remaining|reserve|part of)\b", text)
            ):
                unit = item.unit or ""
                if unit.casefold() == "optional" or item.quantity.casefold().endswith(
                    unit.casefold()
                ):
                    unit = ""
                amount = " ".join(filter(None, (item.quantity, unit, item.name)))
                if amount.casefold() not in text:
                    if uses[i] > 1:
                        amount = "Batch total · " + amount
                    if item.preparation_state and not re.search(
                        r"\b(?:boil|mash|peel|slice|chop|dice|grate|crush|grind)\b", text
                    ):
                        amount += ", " + item.preparation_state
                    details.append(amount + (" (optional)" if item.optionality else ""))
        attentive = _ATTENTION.search(text) or any(
            c.step_id == sid and (c.flame_intensity or c.temperature)
            for c in recipe.cooking_conditions
        )
        passive = bool(
            re.match(
                r"^(?:let|leave|allow|set aside|rest|soak|chill|marinate|refrigerate|cool|proof|wait)\b",
                text,
            )
            and _WAIT.search(text)
            and not attentive
            and not re.search(
                r"\b(?:then|every|occasionally|shape|mix|while|monitor|check|until ready to|and)\b",
                text,
            )
        )
        heating = _HEAT.search(text)
        guides[sid] = StepGuide(
            position,
            stage,
            label,
            step.action,
            tuple(dict.fromkeys(details)),
            frozenset(tools),
            links[sid],
            _duration(step.duration),
            passive,
            bool(_PREP.match(text) and not attentive and not _WAIT.search(text)),
            bool(heating and not _USE.search(text[heating.end() :])),
        )
    return guides


def next_primary(session: CookingSession) -> int:
    """Prefer source order, deferring standalone heating until the next use is ready."""
    guides = _guides(session.recipe_snapshot, session.recipe_version)
    steps = session.recipe.instructions
    ready = session.available_next_steps
    done = set(session.completed_steps)
    for sid in ready:
        card = guides[sid]
        if card.preheat:
            following = [s for s in steps[card.position :] if s.step_id not in done]
            use = next(
                (s for s in following if sid in s.dependencies or _USE.search(s.action.lower())),
                None,
            )
            if use is None and any(guides[i].prep for i in ready):
                continue
            if use and (following[0] != use or not set(use.dependencies) <= done | {sid}):
                continue
        return sid
    # When every root is a prerequisite, the dependency graph takes priority.
    return ready[0]


def cooking_schedule(
    session: CookingSession,
    *,
    now: datetime | None = None,
    equipment: list[str] | None = None,
    pending: bool = False,
    unavailable: tuple[str, ...] = (),
) -> dict:
    """Recommend at most one independent, timed preparation during a passive wait."""
    guides = _guides(session.recipe_snapshot, session.recipe_version)
    sid = session.current_step
    if sid is None:
        return {}
    guide = guides[sid]
    viewing = sid in session.completed_steps
    remaining = min((t.remaining(now) for t in session.active_timers), default=0)
    allowed = None if equipment is None else {e.casefold() for e in equipment}
    unavailable_tools = {name.casefold() for name in unavailable}
    parallel = None
    if (
        session.status == "in_progress"
        and not pending
        and not viewing
        and guide.passive
        and len(session.active_steps) == 1
        and remaining > 0
        and not any(
            m.get("action") == "recovery" and m.get("step_id") == sid
            for m in session.modification_history
        )
    ):
        consumed = {use["ingredient_id"] for use in session.ingredients_consumed}
        used = {
            i for i, item in enumerate(session.recipe.ingredients) if item.ingredient_id in consumed
        }
        for other in session.available_next_steps:
            candidate = guides[other]
            if (
                candidate.position <= guide.position
                or candidate.stage > guide.stage + 1
                or not candidate.prep
                or candidate.seconds is None
                or candidate.seconds <= 0
                or candidate.seconds + 30 > remaining
                or not candidate.ingredients
                or not guide.ingredients
                or candidate.ingredients & (guide.ingredients | used)
                or candidate.equipment & unavailable_tools
                or candidate.equipment & guide.equipment
                or (allowed is not None and not candidate.equipment <= allowed)
            ):
                continue
            parallel = {"step_id": other, "action": candidate.action, "seconds": candidate.seconds}
            break
    hint = next(
        (
            h.tip
            for h in session.instruction_tips
            if h.step_id == sid and session.tips_version == session.recipe_version
        ),
        None,
    )
    return {
        "stage": {
            "number": guide.stage,
            "total": max(c.stage for c in guides.values()),
            "name": guide.label,
        },
        "viewing_previous": viewing,
        "primary": {
            "step_id": sid,
            "position": guide.position,
            "action": guide.action,
            "details": list(guide.details),
            "equipment": sorted(guide.equipment),
            "tip": hint,
            "recovery": [
                m["instruction"]
                for m in session.modification_history
                if m.get("action") == "recovery" and m["step_id"] == sid
            ],
        },
        "parallel": parallel,
        "passive": guide.passive,
        "deferred_steps": [
            i for i in session.available_next_steps if not parallel or i != parallel["step_id"]
        ],
        "timer_due": bool(session.active_timers and remaining == 0),
    }
