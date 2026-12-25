"""Compare complete recipe snapshots for sequencing and measurement defects."""

import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from graphlib import CycleError, TopologicalSorter

from cookmate_schema import StructuredRecipe
from src.tools.amounts import _NUMBER, _parse_amount
from src.tools.ingredients import _lookup, _mentions, _name_index, _step_mentions
from src.tools.validation import AdaptationIssue
from src.utils.text import _key, _numeric_text, _words

_UNIT = {
    "g": "g",
    "gram": "g",
    "kg": "kg",
    "kilogram": "kg",
    "ml": "ml",
    "millilitre": "ml",
    "milliliter": "ml",
    "l": "l",
    "litre": "l",
    "liter": "l",
    "tsp": "tsp",
    "teaspoon": "tsp",
    "tbsp": "tbsp",
    "tablespoon": "tbsp",
    "cup": "cup",
}
_PATTERN = "|".join(sorted(_UNIT, key=len, reverse=True))
_MEASURE = re.compile(
    rf"(?<![\w./+−-])(?P<amount>[−+-]?{_NUMBER}(?:\s*(?:[–—-]|\bto\b)\s*{_NUMBER})?)\s*(?P<unit>{_PATTERN})s?\b",
    re.I,
)
_DURATION = re.compile(
    rf"(?P<amount>[−+-]?{_NUMBER}(?:\s*(?:[–—-]|\bto\b)\s*{_NUMBER})?)\s*(?P<unit>h|hrs?|hours?|min|mins|minutes?|s|sec|secs|seconds?)\b",
    re.I,
)
_PREP = re.compile(r"^(?P<verb>chop|dice|slice|mince|grate|purée|puree|mash|shred|blend)\b", re.I)
_INTERMEDIATES = r"batter|dough|filling|marinade|dressing|sauce|paste|pur[eé]e|mixture"
_PRODUCES = re.compile(
    rf"\b(?:make|form|prepare|create|into)\s+(?:a|an)\s+(?:[\w-]+\s+){{0,3}}({_INTERMEDIATES})\b",
    re.I,
)
_CONSUMES = re.compile(
    rf"\b(?:once|when|dip\b[^.]*?\bin|coat\b[^.]*?\bwith|add\b[^.]*?\bto|fold\b[^.]*?\binto)"
    rf"\s+the\s+({_INTERMEDIATES})\b",
    re.I,
)
_SIMPLE_INPUT = re.compile(r"^(?:add|stir in|fold in|whisk in|sprinkle)\s+(.+)$", re.I)
_STEP_REFERENCE = re.compile(
    r"\b(?:after|from|once you (?:finish|complete))\s+step\s+(\d+)\b", re.I
)


@dataclass(frozen=True)
class ConsistencyFinding:
    code: str
    step_ids: tuple[int, ...]
    detail: str
    needs_review: bool = False

    def public_metadata(self) -> dict:
        return {**asdict(self), "step_ids": list(self.step_ids)}


class RecipeConsistencyError(AdaptationIssue):
    """A consistency rejection with machine-readable reasons for evaluation."""

    def __init__(self, findings: list[ConsistencyFinding], detail: str):
        self.findings = findings
        super().__init__("technical", detail)


def _amount(text: str | None) -> tuple[Fraction, Fraction] | None:
    parsed = _parse_amount(text)
    return (parsed[0][0], parsed[0][-1]) if parsed else None


def _unit_bounds(quantity, unit):
    parsed = _parse_amount(quantity)
    if not parsed:
        return None
    key = _UNIT.get(_key(unit or parsed[2]).rstrip("s"))
    if not key:
        return None
    # Use only exact metric conversions. Spoon and cup sizes vary by source.
    factor = 1000 if key in {"kg", "l"} else 1
    dimension = {"kg": "g", "l": "ml"}.get(key, key)
    return dimension, parsed[0][0] * factor, parsed[0][-1] * factor


def step_has_measure(recipe: StructuredRecipe, step, ingredient) -> bool:
    """Detect a source amount in the instruction even if the ingredient entry has no quantity."""
    index = _name_index(recipe)
    pos = recipe.ingredients.index(ingredient)
    text = _numeric_text(step.action)
    for match in _MEASURE.finditer(text):
        head = _words(text[match.end() :])[:5]
        if head and head[0] == "of":
            head = head[1:]
        for end in range(len(head), 0, -1):
            if matches := _lookup(index, head[:end]):
                if matches == {pos}:
                    return True
                break
    return False


def _minutes(match):
    low, high = _amount(match["amount"])
    unit = match["unit"].lower()
    factor = 60 if unit.startswith("h") else Fraction(1, 60) if unit.startswith("s") else 1
    return low * factor, high * factor


def _ancestors(recipe: StructuredRecipe) -> dict[int, set[int]]:
    graph = {step.step_id: step.dependencies for step in recipe.instructions}
    ancestors = {}
    for step_id in TopologicalSorter(graph).static_order():
        ancestors[step_id] = set(graph[step_id]).union(
            *(ancestors[parent] for parent in graph[step_id])
        )
    return ancestors


def inspect_consistency(recipe: StructuredRecipe) -> list[ConsistencyFinding]:
    """Inspect the whole snapshot. Callers can distinguish inherited source defects."""
    findings = []
    index = _name_index(recipe, include_fragments=False)
    hints = _step_mentions(recipe, index)
    known_steps = {step.step_id for step in recipe.instructions}
    if any(set(step.dependencies) - known_steps for step in recipe.instructions):
        return [
            ConsistencyFinding(
                "unknown_dependency", (), "A prerequisite step is missing from the recipe."
            )
        ]
    try:
        ancestors = _ancestors(recipe)
    except CycleError:
        return [
            ConsistencyFinding(
                "cyclic_dependencies", (), "The preparation steps have circular prerequisites."
            )
        ]
    used = set().union(*hints.values())
    loose_hints = _step_mentions(recipe, _name_index(recipe))
    used.update(set().union(*loose_hints.values()))
    amounts = defaultdict(list)
    actions = {}
    earlier = []
    equipment = {}
    producers = defaultdict(set)
    for step in recipe.instructions:
        for produced in _PRODUCES.findall(step.action):
            producers[produced.casefold()].add(step.step_id)

    def report(code, steps, detail, *, review=False):
        findings.append(ConsistencyFinding(code, tuple(steps), detail, review))

    for item in recipe.equipment:
        key = _key(item.name)
        if key in equipment:
            report("duplicate_equipment", (), f"Equipment appears twice: {item.name}.")
        equipment[key] = item.necessity

    for step in recipe.instructions:
        sid = step.step_id
        words = _words(step.action)
        refs = frozenset(hints[sid])
        linked = frozenset(step.ingredient_ids or ())
        for pos in refs:
            item = recipe.ingredients[pos]
            if (
                step.ingredient_ids is not None
                and item.ingredient_id
                and item.ingredient_id not in linked
            ):
                report(
                    "missing_ingredient_link",
                    [sid],
                    f"Step {sid} names {item.name} without its ingredient link.",
                )
        for target in _STEP_REFERENCE.findall(step.action):
            if int(target) not in ancestors[sid]:
                report(
                    "missing_step_dependency",
                    [sid],
                    f"Step {sid} refers to the output of step {target} without requiring it.",
                )

        for consumed in _CONSUMES.findall(step.action):
            sources = producers[consumed.casefold()] - {sid}
            if len(sources) == 1 and not sources <= ancestors[sid]:
                producer = next(iter(sources))
                report(
                    "missing_intermediate_dependency",
                    [sid, producer],
                    f"Step {sid} uses the {consumed} made in step {producer} without requiring it.",
                )

        key = (words, linked)
        if words and key in actions:
            report(
                "duplicate_step",
                [actions[key], sid],
                f"Steps {actions[key]} and {sid} repeat the same instruction.",
            )
        actions[key] = sid
        clauses = [_words(part) for part in re.split(r"[.;\n]", step.action)]
        meaningful = [part for part in clauses if len(part) >= 4]
        if len(meaningful) != len(set(meaningful)):
            report("repeated_action", [sid], f"Step {sid} repeats an instruction within the step.")
        for clause in re.split(r"[.;\n]", step.action):
            match = _SIMPLE_INPUT.fullmatch(clause.strip())
            if not match or len(_words(match[1])) > 6 or _mentions(index, match[1]):
                continue
            term = " ".join(_words(match[1]))
            if (
                re.search(
                    rf"\b(?:{_INTERMEDIATES}|it|them|more|rest|remaining|needed|taste)\b",
                    term,
                    re.I,
                )
                or term.startswith(("to ", "until ", "with "))
                or _MEASURE.search(_numeric_text(match[1]))
            ):
                continue
            report(
                "unlisted_input",
                [sid],
                f"Check the input named in '{clause.strip()}'.",
                review=True,
            )

        verb = _PREP.match(step.action)
        for prior_id, prior_words, prior_refs, prior_verb in earlier:
            if not refs or refs != prior_refs or words == prior_words:
                continue
            a, b = set(words), set(prior_words)
            if min(len(a), len(b)) >= 5 and len(a & b) / len(a | b) >= 0.8:
                report(
                    "similar_steps",
                    [prior_id, sid],
                    "Similar instructions may duplicate work or describe separate batches.",
                    review=True,
                )
            elif (
                verb
                and prior_verb
                and verb["verb"].lower() != prior_verb["verb"].lower()
                and (prior_id in ancestors[sid] or sid in ancestors[prior_id])
                and len(refs) == 1
                and not re.search(
                    r"\b(?:half|portion|remaining|rest|then|separately)\b", step.action, re.I
                )
                and not re.search(
                    r"\b(?:half|portion|remaining|rest|then|separately)\b", " ".join(prior_words)
                )
            ):
                report(
                    "prep_sequence",
                    [prior_id, sid],
                    "Different preparation commands for the same ingredient may conflict.",
                    review=True,
                )
        earlier.append((sid, words, refs, verb))

        action = _numeric_text(step.action)
        for match in _MEASURE.finditer(action):
            # Bind a measurement only to an ingredient named immediately after it.
            tail = _words(action[match.end() :])[:7]
            if tail and tail[0] == "of":
                tail = tail[1:]
            possible = set()
            for end in range(len(tail), 0, -1):
                possible = _lookup(index, tail[:end])
                if possible:
                    break
            try:
                quantity = _unit_bounds(match["amount"], match["unit"])
            except ValueError:
                report(
                    "invalid_step_amount",
                    [sid],
                    f"Step {sid} has an invalid measurement: {match.group()}.",
                )
                continue
            if quantity and len(possible) == 1:
                pos = next(iter(possible))
                amounts[pos].append((sid, quantity))
            elif tail and re.search(
                r"\b(?:add|mix|pour|fold|stir|whisk|sprinkle|combine)\b",
                action[: match.start()],
                re.I,
            ):
                report(
                    "unmatched_measured_input",
                    [sid],
                    f"Check what the measured input '{match.group()}' refers to.",
                    review=True,
                )

        field = _DURATION.fullmatch(_numeric_text(step.duration or ""))
        stated = list(_DURATION.finditer(action))
        try:
            if field:
                declared = _minutes(field)
                if len(stated) == 1:
                    timing = _minutes(stated[0])
                    if max(declared[0], timing[0]) > min(declared[1], timing[1]):
                        report(
                            "conflicting_duration",
                            [sid],
                            f"Step {sid} gives a different time in the instruction and duration field.",
                        )
            for value in stated:
                _minutes(value)
        except ValueError:
            report(
                "invalid_duration", [sid], f"Step {sid} has a nonpositive or reversed time range."
            )

    linked_ids = {item for step in recipe.instructions for item in step.ingredient_ids or []}
    for pos, item in enumerate(recipe.ingredients):
        if pos not in used and item.ingredient_id not in linked_ids:
            report("unused_ingredient", (), f"No instruction uses {item.name}.")
        try:
            parsed = _parse_amount(item.quantity)
            if parsed and item.unit and parsed[2]:
                inline, separate = (
                    _unit_bounds(item.quantity, None),
                    _unit_bounds(item.quantity, item.unit),
                )
                if inline and separate and inline != separate:
                    report(
                        "conflicting_ingredient_units",
                        (),
                        f"{item.name} has different units in its amount and unit fields.",
                    )
            total = _unit_bounds(item.quantity, item.unit)
        except ValueError:
            continue  # The shared schema/quantity validator already reports these.
        if not total:
            continue
        unit, _, high = total
        # A generous ceiling for a single ingredient in a home-cooking batch.
        if (unit in {"g", "ml"} and high > 100_000) or (
            unit in {"cup", "tsp", "tbsp"} and high > 10_000
        ):
            report(
                "impractical_batch_amount",
                (),
                f"The listed measurement for {item.name} exceeds a home-cooking batch.",
            )
        compatible = [(sid, quantity[1]) for sid, quantity in amounts[pos] if quantity[0] == unit]
        if sum(low for _, low in compatible) > high:
            report(
                "step_amount_exceeds_batch",
                tuple(dict.fromkeys(sid for sid, _ in compatible)),
                f"The measured steps use more {item.name} than the ingredient list supplies.",
            )
    return list(dict.fromkeys(findings))


def validate_consistency(
    before: StructuredRecipe, candidate: StructuredRecipe
) -> list[ConsistencyFinding]:
    """Reject new deterministic defects and return focused candidates for semantic review."""
    previous = set(inspect_consistency(before))
    original = {step.step_id: step for step in before.instructions}
    changed = {
        step.step_id for step in candidate.instructions if step != original.get(step.step_id)
    }
    new = [
        finding
        for finding in inspect_consistency(candidate)
        if finding not in previous
        or (
            finding.code in {"missing_step_dependency", "missing_intermediate_dependency"}
            and finding.step_ids[0] in changed
        )
    ]
    errors = [finding for finding in new if not finding.needs_review]
    if errors:
        raise RecipeConsistencyError(errors, " ".join(finding.detail for finding in errors[:4]))
    return new
