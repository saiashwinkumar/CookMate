"""Resolve edits against the draft and prior answers before dispatch."""

import re
from copy import deepcopy
from fractions import Fraction

from text_to_num import alpha2digit

from src.schemas.modifications import SubstituteIngredient, UpdateQuantity
from src.schemas.review import AgentDecision, AgentState
from src.tools.amounts import _NUMBER, _parse_amount, _servings
from src.tools.ingredients import _mentions, _name_index
from src.tools.registry import _resolve_plan_target
from src.utils.text import _forms, _key, _numeric_text, _words


def _merge_operations(identified: list[dict], incoming: list[dict]) -> list[dict]:
    """Keep prior operations in order and add only new edits from this answer."""
    result = deepcopy(identified)
    for op in incoming:
        if op in result:
            continue
        if op["operation"] == "scale_servings":
            # A revised serving count replaces the earlier target.
            result = [old for old in result if old["operation"] != "scale_servings"]
        result.append(op)
    # Relative changes must use the scaled amounts, even if the model reversed the list.
    return sorted(result, key=lambda op: op["operation"] != "scale_servings")


def _has_amount(text: str) -> bool:
    """Require a quantity in the user's own words rather than a model-suggested number."""
    normalized = alpha2digit(text.casefold().replace("-", " "), "en", threshold=0)
    # A separate party size is not evidence of a requested ingredient amount.
    normalized = re.sub(
        r"\b(?:for|serves?|serving)\s+\d+\b|\b\d+\s+(?:people|diners|servings|of us)\b",
        " ",
        normalized,
    )
    if any(c.isnumeric() for c in normalized):
        return True
    # English irregular fraction and multiplier words aren't parsed by text_to_num.
    return bool(
        re.search(r"\b(?:half|halv(?:e|ed|es|ing)|quarters?|double|triple|twice)\b", normalized)
    )


def _fractional_change(text, proposed):
    """Preserve exact fractions when a single unambiguous fraction was spoken."""
    words = alpha2digit(_numeric_text(text.casefold().replace("-", " ")), "en", threshold=0)
    # Irregular English fractions aren't converted by text_to_num.
    words = re.sub(r"\bhalf\b", "1/2", words)
    words = re.sub(r"\bquarters?\b", "4th", words)
    ratio = re.findall(r"\b(?:(\d+)\s+)?(\d+)(?:st|nd|rd|th)s?\b|\b(\d+)/(\d+)\b", words)
    if len(ratio) != 1:
        return proposed
    count, order, num, den = ratio[0]
    denominator = int(order or den)
    if not denominator:
        raise ValueError("A fraction needs a positive denominator.")
    part = Fraction(int(count or num or 1), denominator)
    if re.search(r"\b(?:reduce|cut|decrease|lower)\b.*\bby\b|\bless\b", words):
        return str(1 - part)
    if re.search(r"\b(?:reduce|cut|decrease|lower)\b.*\bto\b", words):
        return str(part)
    return proposed


def _ground_totals(recipe, message, edits):
    """Keep explicit batch totals literal, even when the model inferred a multiplier."""
    text = _numeric_text(alpha2digit(message.casefold(), "en", threshold=0))
    names = {name for item in recipe.ingredients for name in [item.name, *item.aliases]}
    names.update(op["replacement"] for op in edits if op["operation"] == "substitute_ingredient")
    quantity_ops = {"adjust_quantity", "update_ingredient_quantity"}
    names.update(op["ingredient"] for op in edits if op["operation"] in quantity_ops)
    if not names:
        return edits
    labels = "|".join(re.escape(x) for x in sorted(names, key=len, reverse=True))
    # Match a stated measurement, not a bare fraction of the current amount.
    pattern = re.compile(
        rf"(?<![\w./])(?P<amount>{_NUMBER})\s*(?P<unit>(?!of\b)[^\W\d_]+)\s+"
        rf"(?:of\s+)?(?:the\s+)?(?P<name>{labels})(?!\w)\s+"
        r"(?:in total|total|altogether|for the (?:whole|entire) batch)\b",
        re.I,
    )
    result = list(edits)
    totals = {}
    for match in pattern.finditer(text):
        name = match["name"]
        indices = [
            i
            for i, op in enumerate(result)
            if op["operation"] in quantity_ops and _key(op["ingredient"]) == _key(name)
        ]
        if len(indices) > 1:
            continue  # Let plan validation report the conflict.
        if not indices and not re.search(r"\buse\s+(?:only\s+|just\s+)?$", text[: match.start()]):
            continue
        exact = UpdateQuantity(
            operation="update_ingredient_quantity",
            ingredient=name,
            quantity=match["amount"],
            unit=match["unit"],
        ).model_dump()
        if _key(name) in totals and totals[_key(name)] != exact:
            raise ValueError(f"Conflicting totals for {name}. Specify one final amount.")
        totals[_key(name)] = exact
        if indices:
            result[indices[0]] = exact
        else:
            result.append(exact)
    return result


def _resolve_operations(state: AgentState, message: str, decision: AgentDecision) -> AgentDecision:
    """Combine a clarification answer with the saved plan without executing it."""
    pending = state["pending_request"]
    constraints = decision.constraints.copy()
    previous = []
    messages = [message]
    if pending:
        history = state["recipe_history"]
        if (pending["recipe_id"], pending["version"]) != (
            history.recipe_id,
            history.current_version,
        ):
            raise ValueError(
                "The draft changed. Cancel the pending request and review the current version."
            )
        messages += [
            pending["original_request"],
            *(entry["answer"] for entry in pending["answers"]),
        ]
        previous = pending["identified_operations"]
        constraints = list(dict.fromkeys(pending["constraints"] + constraints))
    incoming = decision.model_dump(exclude_none=True)["operations"]
    if pending and pending.get("needs_base_servings"):
        # Here the answer refers to the source recipe, not a new target.
        counts = re.findall(r"\b\d+\b", alpha2digit(message.casefold(), "en", threshold=0))
        if len(counts) != 1 or int(counts[0]) <= 0:
            decision = AgentDecision(
                intent="clarify",
                operations=previous,
                constraints=constraints,
                requires_clarification=True,
                clarification_question=pending["question"],
            )
            decision._needs_base_servings = True
            return decision
        complete = deepcopy(previous)
        scale = next(op for op in complete if op["operation"] == "scale_servings")
        scale["base_servings"] = int(counts[0])
        return AgentDecision(
            intent="modify_recipe",
            operations=complete,
            constraints=constraints,
            requires_clarification=False,
        )
    if any(op["operation"] == "scale_servings" for op in previous):
        # Preserve the pending group size if the model echoes the original draft instead.
        counts = re.findall(r"\d+", alpha2digit(message.casefold(), "en", threshold=0))
        incoming = [
            op
            for op in incoming
            if op["operation"] != "scale_servings" or str(op["target_servings"]) in counts
        ]
    recipe = state["recipe_history"].draft_recipe
    if decision.intent == "modify_recipe":
        incoming = _ground_totals(recipe, message, incoming)
    edits = _merge_operations(previous, incoming)

    # Keep a standalone dietary restriction verbatim. Naming one ingredient can narrow its scope.
    if not pending and len(edits) == 1 and edits[0]["operation"] == "adapt_diet":
        edits[0]["requirement"] = message
        constraints = [message]

    # Check replacement names against user messages, never the assistant's guesses.
    def supplied(name):
        words = _words(name)
        forms = set(_forms(words))
        for text in messages:
            tokens = _words(text)
            for start in range(len(tokens) - len(words) + 1):
                if forms.intersection(_forms(tokens[start : start + len(words)])):
                    return True
        return False

    question = decision.clarification_question
    needs_final_amount = None
    confirmed = []
    index = _name_index(recipe)
    user_mentions = set().union(*(_mentions(index, text) for text in messages))
    replacements = {
        _key(op["replacement"]): SubstituteIngredient.model_validate(op)
        for op in edits
        if op["operation"] == "substitute_ingredient" and supplied(op["replacement"])
    }
    for edit in edits:
        kind = edit["operation"]
        if kind == "scale_servings" and edit not in previous:
            # Do not mistake a copy of the draft's serving count for a new request.
            count = str(edit["target_servings"])
            if count == recipe.recipe.servings and count not in re.findall(
                r"\d+", alpha2digit(message.casefold(), "en", threshold=0)
            ):
                continue
        if kind == "substitute_ingredient" and not supplied(edit["replacement"]):
            question = question or f"What should replace {edit['original']}?"
            continue
        if kind in {"adjust_quantity", "update_ingredient_quantity"}:
            try:
                target, item = _resolve_plan_target(recipe, edit["ingredient"], replacements)
            except ValueError:
                question = f"Which ingredient in this draft do you mean by '{edit['ingredient']}'?"
                continue
            edit["ingredient"] = target
            if edit not in previous:
                pos = recipe.ingredients.index(item)
                # A short answer can refer to a single target in the preceding question.
                offered = _mentions(index, pending["question"]) if pending else set()
                if pos not in user_mentions and offered != {pos} and not supplied(target):
                    question = "Which ingredient in this recipe would you like to adjust?"
                    continue
                if not _has_amount(message):
                    question = f"How much {item.name} should I use, or by what fraction should I change it?"
                    continue
                if kind == "adjust_quantity" and sum(e["operation"] == kind for e in edits) == 1:
                    edit["factor"] = _fractional_change(message, edit["factor"])
            if not _parse_amount(item.quantity):
                if kind == "adjust_quantity" or not (item.unit or edit.get("unit")):
                    needs_final_amount = target
                    question = (
                        f"The recipe gives no measured amount for {target}. "
                        "What final quantity and unit should I use for the whole batch?"
                    )
                    continue
        if edit not in confirmed:
            confirmed.append(edit)

    # Repeating only the saved portion cannot resolve the missing part.
    if (
        pending
        and pending.get("needs_final_amount")
        and not any(
            e["operation"] == "update_ingredient_quantity"
            and e["ingredient"] == pending["needs_final_amount"]
            for e in confirmed
        )
    ):
        needs_final_amount = pending["needs_final_amount"]
        question = question or pending["question"]
    if pending and confirmed == previous and not question:
        question = pending["question"]
    needs_base = False
    if not question and any(op["operation"] == "scale_servings" for op in confirmed):
        try:
            _servings(recipe.recipe.servings)
        except ValueError:
            needs_base = True
            question = "How many people do the original quantities serve, before scaling?"
    if not confirmed and not question:
        question = "What would you like to change about this dish?"
    resolved = AgentDecision(
        intent="clarify" if question else "modify_recipe",
        operations=confirmed,
        constraints=constraints,
        requires_clarification=bool(question),
        clarification_question=question,
    )
    resolved._needs_final_amount = needs_final_amount
    resolved._needs_base_servings = needs_base
    return resolved
