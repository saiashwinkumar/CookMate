"""Text interfaces for the CookMate product demo and isolated review experiments."""

import json
import re
from textwrap import fill, indent
from time import perf_counter
from typing import NamedTuple

import pandas as pd
from langgraph.graph.state import CompiledStateGraph

from cookmate_schema import StructuredRecipe
from src.agents.commands import cooking_command
from src.agents.review import AgentTools
from src.config import settings
from src.ingestion.extraction import load_structured_recipes
from src.schemas.events import COOK, DISCOVERY, DONE, ENDED, INGREDIENTS, SERVINGS, TIME
from src.schemas.review import AgentState, initialise_agent_state
from src.schemas.state import CookMateState
from src.tools.history import restore_history
from src.tools.ingredients import _ingredient
from src.tools.sessions import cooking_tasks, restore_cooking_session
from src.workflows import build_session_graph, initialise_session, invoke_event
from src.workflows.customization import draft
from src.workflows.review import agent_turn, begin_recipe_review, recommend_recipe
from src.workflows.state import cooking_state, load_review
from tests.catalog import catalog_snapshot
from tests.fixtures import compound_review


def demonstrate_tool_execution() -> AgentState:
    demo = compound_review()
    item = demo["original_recipe"].ingredients[0]
    for step, snapshot in zip(demo["tool_results"], demo["intermediate_recipes"], strict=True):
        amount = _ingredient(snapshot, item.name)
        print(
            f"V{step['version']}  {step['tool']:<28} {step['status']}  "
            f"{snapshot.recipe.servings} servings  {amount.quantity} {amount.unit} {amount.name}"
        )
    return demo


def run_interactive_test(
    recipe: StructuredRecipe | None = None, *, tools: AgentTools | None = None
) -> AgentState:
    """Run the notebook conversation loop using the saved pool or an explicit recipe."""
    if recipe is None and tools is None:
        recipes, suggestion = load_structured_recipes()
        tools = AgentTools(recipes=[*recipes, suggestion])
    s = initialise_agent_state()

    if recipe is None:
        s.update(recommend_recipe(s, tools=tools))
    else:
        begin_recipe_review(s, recipe)
    print("\nCOOKMATE TEST SESSION")
    print("=" * 60)
    print(s["response"])

    while s["status"] not in {"approved", "ended"}:
        message = input("\nYou: ").strip()

        if message.lower() == "exit":
            break

        if not message:
            continue

        if message == "/recipe":
            print(s["draft_recipe"].model_dump_json(indent=2))
            continue

        if message == "/history":
            print(pd.DataFrame(s["recipe_history"].modification_history))
            continue

        if message == "/pending":
            print(s["pending_request"])
            continue

        before_version = s["recipe_version"]

        start = perf_counter()

        try:
            answer = agent_turn(s, message, tools=tools)
        except Exception as exc:
            print("Unexpected error:", repr(exc))
            continue

        elapsed = perf_counter() - start
        print("\nCookMate:")
        print(answer)
        print("\n" + "-" * 60)
        print("DEBUG INFORMATION")
        print("-" * 60)
        print("Intent:", s["intent"])
        print("Status:", s["status"])
        print("Version:", before_version, "->", s["recipe_version"])
        print("Latency:", round(elapsed, 2), "seconds")

        if s["decision"] is not None:
            print("\nPlanner decision:")
            print(s["decision"].model_dump_json(indent=2, exclude_none=True))
        print("\nPending request:")
        print(s["pending_request"])
        print("\nCurrent ingredients:")
        print(
            pd.DataFrame(
                [
                    {"ingredient": item.name, "quantity": item.quantity, "unit": item.unit}
                    for item in s["draft_recipe"].ingredients
                ]
            )
        )

    return s


class _Choice(NamedTuple):
    label: str
    event: str
    payload: dict


_LABELS = {
    "load_home": "Refresh suggestions",
    "browse_recipes": "Browse all recipes",
    "search_recipes": "Search by dish, ingredients or preferences",
    "accept_recipe": "Choose this recipe",
    "missing_ingredients": "I’m missing ingredients",
    "insufficient_time": "Set a time limit",
    "clear_constraints": "Clear ingredient and time limits",
    "accept_proposal": "Approve this proposal",
    "reject_proposal": "Reject this proposal",
    "back_to_home": "Back to recipes",
    "back_to_review": "Back to recipe review",
    "set_servings": "Change servings",
    "confirm_checklist": "Confirm ingredients and equipment",
    "start_cooking": "Start cooking",
    "previous_step": "Read the previous step",
    "return_to_active": "Return to the active step",
    "show_instructions": "Read all instructions",
    "check_timers": "Check timers",
    "end_session": "Exit",
}


def _card(row: dict) -> str:
    parts = [row["recipe_name"]]
    if row["servings"]:
        parts.append(f"serves {row['servings']}")
    parts.extend(x for x in (row["cooking_time"], row["difficulty"]) if x)
    return " · ".join(parts)


def _choices(state: CookMateState) -> list[_Choice]:
    """Bind each displayed choice to the IDs on this particular checkpoint."""
    phase = state["phase"]
    actions = state["response"]["available_actions"].copy()
    if phase == DISCOVERY:
        actions = list(dict.fromkeys([*actions, "browse_recipes", "load_home"]))
    if phase == INGREDIENTS:
        return [
            _Choice(
                item.name + (" (optional)" if item.optionality else ""),
                "submit_ingredients",
                {"ingredient_ids": [item.ingredient_id]},
            )
            for item in draft(state).ingredients
        ]
    if phase == TIME:
        return []
    if phase == SERVINGS:
        if not draft(state).recipe.servings:
            return [_Choice("Approve original quantities and start cooking", "original", {})]
        return []
    if phase == DONE:
        return [_Choice("Start a fresh session", "reset", {}), _Choice("Exit", "end_session", {})]

    session = state["cooking_session"]
    choices = []
    for action in actions:
        if action == "select_recipe":
            for row in state["recommendations"]:
                choices.append(_Choice(_card(row), action, {"recipe_id": row["recipe_id"]}))
        elif action in {"complete_step", "start_step", "start_timer"}:
            key = "available_next_steps" if action == "start_step" else "active_steps"
            verb = {
                "complete_step": "Complete step",
                "start_step": "Start step",
                "start_timer": "Set timer for step",
            }[action]
            for sid in session[key]:
                choices.append(_Choice(f"{verb} {sid}", action, {"step_id": sid}))
        elif action == "user_message" and phase == COOK:
            choices.append(_Choice("Ask a cooking question", "question", {}))
            if (
                not state["pending_proposal"]
                and session["status"] == "in_progress"
                and session["current_step"] in session["active_steps"]
            ):
                choices.append(_Choice("Report a problem", "problem", {}))
        else:
            payload = {}
            if action in {"accept_proposal", "reject_proposal"}:
                payload = {"proposal_id": state["pending_proposal"]["proposal_id"]}
            if action in {"confirm_checklist", "start_cooking"}:
                history = state["recipe_history"]
                payload = {"recipe_id": history["recipe_id"], "version": history["current"]}
            label = _LABELS.get(action, action.replace("_", " ").capitalize())
            if action == "user_message":
                label = "Ask a question or send a message"
            choices.append(_Choice(label, action, payload))
    if (state["pending_proposal"] or {}).get("kind") == "adaptation":
        choices.extend(
            [
                _Choice(
                    "Suggest a substitute",
                    "user_message",
                    {"message": "Suggest a compatible substitute for the missing ingredient."},
                ),
                _Choice(
                    "Explore a variation",
                    "user_message",
                    {"message": "Suggest another variation using my available ingredients."},
                ),
            ]
        )
    return choices


def _recipe_lines(recipe: StructuredRecipe, *, instructions: bool = False) -> list[str]:
    lines = [recipe.recipe.name, "Ingredients"]
    for item in recipe.ingredients:
        amount = item.quantity or ""
        unit = item.unit or ""
        if unit.casefold() == "optional" or amount.casefold().endswith(" " + unit.casefold()):
            unit = ""
        detail = " ".join(v for v in (amount, unit, item.name) if v)
        if item.preparation_state:
            detail += f" · {item.preparation_state}"
        lines.append(f"  • {detail}" + (" (optional)" if item.optionality else ""))
    if recipe.equipment:
        lines.append("Equipment · " + ", ".join(item.name for item in recipe.equipment))
    if instructions:
        lines.extend(_instructions(recipe.model_dump(mode="json")))
    return lines


def _instruction(step: dict) -> str:
    action = step["action"]
    duration = step.get("duration")
    if duration and duration.casefold() not in action.casefold():
        return f"{action} ({duration})"
    return action


def _instructions(data: dict) -> list[str]:
    lines = []
    for step in data.get("instructions", []):
        lines.append(f"  {step['step_id']}. {_instruction(step)}")
    for condition in data.get("cooking_conditions", []):
        cues = [f"{k.replace('_', ' ')} {v}" for k, v in condition.items() if k != "step_id" and v]
        if cues:
            heading = f"Step {condition['step_id']}" if condition.get("step_id") else "Note"
            lines.append("  • " + " · ".join([heading, *cues]))
    return lines


def _display(state: CookMateState) -> str:
    """Format the reply and retain important context after questions or errors."""
    reply = state["response"]
    kind, data = reply["type"], reply["data"]
    message = reply["message"]
    if kind == "error":
        message = f"Please try again · {message}"
    if data.get("severity") == "warning":
        message = f"Warning · {message}"
    lines = [message]
    if kind in {"recipe_preview", "ingredient_checklist"}:
        lines = [f"{_card(data)} · v{data['version']}", *_recipe_lines(draft(state))[1:], message]
    if state["phase"] == SERVINGS and not draft(state).recipe.servings:
        if kind == "numeric_input":
            lines.clear()
        lines += [
            "The source gives no serving count. Review the original quantities before approving.",
            *_recipe_lines(draft(state), instructions=True),
        ]
    if kind == "preparation_overview":
        lines.append(_card(data))
    lines.extend(_instructions(data))
    if state["phase"] == COOK:
        session = restore_cooking_session(state["cooking_session"])
        if kind == "cooking_tasks" and state["event"] in {
            "complete_step",
            "start_step",
            "start_cooking",
        }:
            lines.clear()  # The graph's default message repeats the task list.
        count = len(session.completed_steps)
        total = len(session.recipe.instructions)
        lines.append(
            f"{session.status.replace('_', ' ').title()} · {count}/{total} complete · viewing step {session.current_step}"
        )
        for task in data.get("tasks") or cooking_tasks(session):
            lines.append(f"  {task['status'].title()} {task['step_id']} · {_instruction(task)}")
            lines.extend(f"    Recovery · {instruction}" for instruction in task["recovery"])
        for timer in data.get("timers", []):
            lines.append(f"  {timer['label']} · {timer['remaining']:.0f} s remaining")
    if (
        state["recipe_history"]
        and state["recipe_history"]["current"]
        and kind
        in {"recipe_preview", "ingredient_checklist", "preparation_overview", "cooking_tasks"}
    ):
        # Source instructions may still mention an ingredient removed during review.
        history = restore_history(state["recipe_history"])
        original = history.original_recipe.recipe.remarks
        lines.extend(
            f"  Edit note · {note}"
            for note in history.draft_recipe.recipe.remarks
            if note not in original
        )
    if kind == "completion":
        lines.append(f"{len(data['completed_steps'])} steps · {data['progress']}%")
    if kind == "modification_proposal":
        if decision := data.get("adaptation"):
            lines.append(f"Proposed dish · {data['preview']['recipe_name']}")
            for change in decision["changes"]:
                line = (
                    change["action"].replace("_", " ").capitalize() + " · " + change["ingredient"]
                )
                replacement = change.get("replacement")
                if replacement:
                    line += " → " + replacement["name"]
                item = replacement or change
                lines.append(
                    line
                    + " "
                    + " ".join(item[k] for k in ("quantity", "unit", "preparation") if item.get(k))
                )
                if replacement:
                    lines.append(
                        "  " + replacement["differences"] + " " + replacement["limitations"]
                    )
            for step in decision["instruction_changes"]:
                lines.append(f"  Step {step['step_id']} · {step['action'] or 'Skip this step'}")
            if impact := decision.get("expected_impact"):
                lines.append("Impact · " + " · ".join(impact.values()))
            lines.append("Basis · " + decision["evidence_basis"].replace("_", " "))
        lines.append("Proposed ingredients · " + ", ".join(data["preview"]["ingredients"]))
        lines.extend(str(note) for note in data["notes"])
    lines.extend(f"  Alternative · {option}" for option in data.get("alternatives", []))
    for source in data.get("sources", []):
        lines.append(
            f"  [{source['number']}] {source['title']} · {source.get('source') or source.get('kind')}"
        )
    if data.get("source"):
        lines.append(data["source"])
    if pending := data.get("pending_proposal"):
        description = (
            pending.get("summary")
            or pending.get("instruction")
            or ", ".join(
                op["operation"].replace("_", " ")
                + " "
                + (op.get("ingredient") or op.get("original", ""))
                for op in pending["operations"]
            )
        )
        lines.append(f"Still awaiting approval · {description}")
    if data.get("pending_question") and data["pending_question"] not in message:
        lines.append(f"Still open · {data['pending_question']}")
    return "\n".join(
        fill(
            line, width=92, subsequent_indent="    ", break_long_words=False, break_on_hyphens=False
        )
        for text in lines
        for line in text.splitlines()
    )


_PROMPTS = {
    "start_timer": ("seconds", "Timer length in seconds"),
    "set_servings": ("servings", "Number of servings"),
    "search_recipes": ("query", "What would you like to cook?"),
    "user_message": ("message", "Your message"),
    "question": ("message", "Your cooking question"),
    "problem": ("message", "What went wrong?"),
}


def _menu(state: CookMateState, choices: list[_Choice]) -> None:
    phase = state["phase"]
    for i, choice in enumerate(choices, 1):
        print(f"  {i:>2}  {choice.label}")
    if phase == INGREDIENTS:
        print("  Enter one or more numbers or names, separated by commas.  0  Cancel")
    elif phase == TIME:
        print("  Enter your time limit in minutes.  0  Cancel")
    elif phase == SERVINGS:
        if not choices:
            print(f"  Enter a serving count (originally {draft(state).recipe.servings}).")
        print("  0  Back to review")
    elif phase == DISCOVERY:
        print("  Pick a number or describe a dish to search.")
    elif phase == COOK:
        print("  Pick a number or type a question, problem, or kitchen command.")
    elif phase != DONE:
        print("  Pick a number or type a message.")
    print("  help · back · cancel · recipe · history · debug · reset · exit", flush=True)


def _number(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise ValueError("Enter a positive whole number.")
    return int(text)


def _pick(choices: list[_Choice], text: str) -> _Choice:
    if text.isdecimal() and 1 <= int(text) <= len(choices):
        return choices[int(text) - 1]
    matches = [
        c
        for c in choices
        if text.casefold()
        in {c.label.casefold(), c.label.removesuffix(" (optional)").casefold(), c.event}
    ]
    if len(matches) == 1:
        return matches[0]
    raise ValueError("Choose a number shown in the menu.")


def _select(state: CookMateState, choices: list[_Choice], text: str) -> _Choice:
    """Map a menu entry or a free-text turn to an existing workflow action."""
    cmd = text.casefold()
    phase = state["phase"]
    actions = state["response"]["available_actions"]
    if cmd in {"back", "cancel", "0"}:
        if "cancel" in actions:
            return _Choice("Cancel", "cancel", {})
        for name in ("back_to_review", "back_to_home", "previous_step"):
            if name in actions and (cmd != "cancel" or phase != COOK):
                return _pick(choices, name)
        if phase == DISCOVERY and cmd != "cancel":
            return _pick(choices, "load_home")
        raise ValueError("There’s nothing to go back to or cancel here.")
    if phase == INGREDIENTS:
        parts = [part.strip() for part in text.split(",")]
        selected = [_pick(choices, part) for part in parts]
        ids = [item.payload["ingredient_ids"][0] for item in selected]
        label = "Missing · " + ", ".join(item.label for item in selected)
        return _Choice(label, "submit_ingredients", {"ingredient_ids": ids})
    if phase == TIME or (phase == SERVINGS and not choices):
        if phase == SERVINGS and ("?" in text or cmd.startswith("ask ")):
            return _Choice(text, "user_message", {"message": text.removeprefix("ask ")})
        field = "minutes" if phase == TIME else "servings"
        value = re.sub(rf"\s+{field[:-1]}s?$", "", cmd)
        return _Choice(
            text, "submit_time" if phase == TIME else "set_servings", {field: _number(value)}
        )
    if re.fullmatch(r"[\d\s.,+-]+", text):
        return _pick(choices, text)
    if state["pending_proposal"] and cmd in {"approve", "accept", "reject", "yes", "no"}:
        return _pick(choices, "reject_proposal" if cmd in {"reject", "no"} else "accept_proposal")
    if phase == DISCOVERY and cmd in {"browse", "home", "search"}:
        return _pick(
            choices,
            {"browse": "browse_recipes", "home": "load_home", "search": "search_recipes"}[cmd],
        )
    if cmd in {entry.label.casefold() for entry in choices} or cmd in {
        entry.event for entry in choices
    }:
        return _pick(choices, text)
    if phase == DISCOVERY:
        return _Choice(text, "search_recipes", {"query": text})
    if phase == COOK:
        event, payload = cooking_command(
            text,
            step_id=state["cooking_session"]["current_step"],
            proposal_id=(state["pending_proposal"] or {}).get("proposal_id"),
        )
        return _Choice(text, event, payload)
    if "user_message" in actions:
        return _Choice(text, "user_message", {"message": text})
    raise ValueError("Choose a menu option or type reset or exit.")


def _debug(before: str, state: CookMateState) -> None:
    print(f"  [debug] {before} → {state['phase']} | {state['event']} → {state['response']['type']}")
    if state["phase"] == ENDED:
        return
    if state.get("decision"):
        print("  Decision ·", json.dumps(state["decision"], ensure_ascii=False))
    if state["phase"] == DISCOVERY and state.get("search_criteria"):
        print("  Search ·", json.dumps(state["search_criteria"], ensure_ascii=False))
    tools = state["tool_results"]
    if state["response"]["type"] == "modification_proposal":
        tools = state["pending_proposal"]["results"]
    for result in tools:
        details = {key: value for key, value in result.items() if key != "changes"}
        print("  Tool ·", json.dumps(details, ensure_ascii=False, default=str))


def _conversation(app: CompiledStateGraph, *, debug: bool) -> list[tuple[str, str]]:
    """Keep the transcript separate from the graph's model context."""
    thread = initialise_session(app)
    state = app.get_state(thread).values
    transcript = [("CookMate", _display(state))]
    print("\nCookMate  ·  Choose a recipe and cook along")
    print("Browse and cook offline. Search and conversation use local Ollama.")
    print(transcript[0][1])
    if debug:
        _debug("start", state)
    pending = None
    while state["phase"] != ENDED:
        choices = _choices(state)
        if pending is None:
            print(f"\n── {state['phase'].replace('_', ' ').title()} ──")
            _menu(state, choices)
        try:
            prompt = _PROMPTS[pending.event][1] + " (or cancel)" if pending else "You"
            raw = input(f"\n{prompt} › ").strip()
            cmd = raw.casefold().removeprefix("/").strip()
            if not cmd:
                raise ValueError("Enter a choice or type help.")
            if cmd in {"exit", "quit"}:
                choice = _Choice("Exit", "end_session", {})
            elif cmd == "reset":
                choice = _Choice("Reset", "reset", {})
            elif cmd == "debug":
                debug = not debug
                print("Debug on" if debug else "Debug off")
                if debug:
                    print(
                        f"  Thread · {state['session_id']} · {settings.LLM_MODEL} · {settings.EMBEDDING_MODEL}"
                    )
                    _debug(state["phase"], state)
                continue
            elif cmd == "help":
                print("Type a menu number or a message. Use browse to see all recipes.")
                print(
                    "back goes to the previous screen or instruction. cancel drops an open request."
                )
                print(
                    "recipe shows the draft. history shows this conversation. debug toggles tracing."
                )
                print(
                    "Kitchen commands · done, steps, back, return, pause, resume, timer 60, timers, ask …, problem …"
                )
                print("reset starts over. exit closes the session.")
                continue
            elif cmd == "history":
                for speaker, message in transcript:
                    print(f"{speaker} › {message}")
                continue
            elif cmd == "recipe":
                if not state["recipe_history"]:
                    raise ValueError("Choose a recipe first.")
                print("\n".join(_recipe_lines(draft(state), instructions=True)))
                continue
            elif pending:
                if cmd in {"back", "cancel"}:
                    pending = None
                    print("Input cancelled.")
                    continue
                field = _PROMPTS[pending.event][0]
                value = _number(raw) if field in {"seconds", "servings"} else raw
                choice = _Choice(
                    f"{pending.label} · {raw}", pending.event, {**pending.payload, field: value}
                )
            else:
                choice = _select(state, choices, raw.removeprefix("/").strip())
                if choice.event in _PROMPTS and _PROMPTS[choice.event][0] not in choice.payload:
                    pending = choice
                    continue

            pending = None
            if choice.event == "reset":
                invoke_event(app, thread, "end_session")
                thread = initialise_session(app)
                transcript.clear()
                print("New session started.")
            elif choice.event == "original":
                # The existing conversational handoff supports recipes with no serving baseline.
                review = load_review(state)
                agent_turn(review, "approve")
                kitchen = cooking_state(review)
                for key in (
                    "preferences",
                    "available_equipment",
                    "available_time_minutes",
                    "missing_names",
                    "role_assessments",
                ):
                    kitchen[key] = state[key]
                app.update_state(thread, kitchen, as_node="handle_event")
            else:
                invoke_event(app, thread, choice.event, **choice.payload)
            previous = state["phase"]
            state = app.get_state(thread).values
            answer = _display(state)
            if choice.event != "reset":
                transcript.append(
                    (
                        "You",
                        choice.label
                        if raw.isdecimal() or choice.event == "submit_ingredients"
                        else raw,
                    )
                )
            transcript.append(("CookMate", answer))
            print("\nCookMate")
            print(indent(answer, "  "))
            if debug:
                _debug(previous, state)
        except (EOFError, KeyboardInterrupt):
            print("\nSession closed.")
            break
        except (ValueError, RuntimeError, OverflowError) as exc:
            print(f"  Please try again · {exc}")
    return transcript


def run_product_demo(*, debug: bool = False) -> list[tuple[str, str]]:
    """Run one continuous notebook conversation against an isolated copy of the catalog."""
    with catalog_snapshot() as catalog:
        return _conversation(build_session_graph(catalog), debug=debug)
