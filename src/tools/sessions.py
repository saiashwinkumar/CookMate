"""Manage cooking progress, active steps, timers and activity records."""

import json
from copy import deepcopy
from datetime import datetime
from math import isfinite

from cookmate_schema import RecipeIngredient, RecipeInstruction
from src.schemas.cooking import CookingSession, CookingTimer
from src.tools.history import RecipeHistory
from src.tools.ingredients import _ingredient
from src.tools.scheduling import next_primary
from src.tools.validation import AdaptationIssue
from src.utils.clock import _now


def start_session(
    history: RecipeHistory, *, session_id: str | None = None, messages: list[dict] | None = None
) -> CookingSession:
    """Focus the recommended eligible action in the selected approved version."""
    if history.approved_version != history.current_version:
        raise ValueError("Approve the currently selected version before starting.")
    recipe = history.approved_recipe
    session = CookingSession(
        **({"session_id": session_id} if session_id is not None else {}),
        recipe_id=history.recipe_id,
        recipe_version=history.approved_version,
        recipe_snapshot=recipe.model_dump_json(),
        # Step IDs used as mapping keys must survive a JSON checkpoint unchanged.
        modification_history=json.loads(json.dumps(history.modification_history)),
        conversation_history=deepcopy(messages or []),
    )

    return start_step(session, next_primary(session))


def _require_running(session: CookingSession) -> None:
    if session.status != "in_progress":
        raise ValueError(f"Session is {session.status}. Cooking actions require an active session.")


def get_current_step(session: CookingSession) -> RecipeInstruction | None:
    """Return the displayed RecipeInstruction, or None when there is no current step."""
    return next((s for s in session.recipe.instructions if s.step_id == session.current_step), None)


def get_available_steps(session: CookingSession) -> list[int]:
    """IDs ready to start, excluding completed steps and work already underway."""
    return session.available_next_steps.copy()


def cooking_tasks(session: CookingSession) -> list[dict]:
    """Include work already underway as well as newly unlocked instructions."""
    ready = get_available_steps(session)
    return [
        {
            **step.model_dump(mode="json"),
            "status": "active" if step.step_id in session.active_steps else "available",
            "recovery": [
                item["instruction"]
                for item in session.modification_history
                if item["action"] == "recovery" and item["step_id"] == step.step_id
            ],
        }
        for step in session.recipe.instructions
        if step.step_id in session.active_steps or step.step_id in ready
    ]


def approve_recovery(session: CookingSession, proposal: dict) -> None:
    """Attach the accepted guidance to active work without changing recipe or progress."""
    _require_running(session)
    if (
        proposal.get("kind") != "recovery"
        or proposal.get("session_id") != session.session_id
        or proposal.get("recipe_id") != session.recipe_id
        or proposal.get("base_recipe_version") != session.recipe_version
        or proposal.get("step_id") != _active_id(session, None)
    ):
        raise ValueError("This recovery proposal no longer matches the current step.")
    session.modification_history.append(
        {"action": "recovery", **deepcopy(proposal), "at": _now().isoformat()}
    )


def start_step(session: CookingSession, step_id: int) -> CookingSession:
    """Focus an active step or start another independent task in parallel."""
    _require_running(session)
    if (
        type(step_id) is not int
        or step_id not in session.active_steps + session.available_next_steps
    ):
        raise ValueError(f"Step {step_id} is blocked, already completed or unknown.")
    if step_id in session.active_steps:
        session.active_steps.remove(step_id)
    session.active_steps.append(step_id)  # Return from a prior instruction to the latest focus.
    session.current_step = step_id
    session.refresh_available()
    return session


def _active_id(session: CookingSession, step_id: int | None) -> int:
    sid = session.current_step if step_id is None else step_id
    if type(sid) is not int or sid not in session.active_steps:
        raise ValueError(
            "Select an active step first. Reading a previous step does not reactivate it."
        )
    return sid


def complete_step(session: CookingSession, step_id: int | None = None) -> CookingSession:
    """Record a physical action once and unlock any newly ready steps."""
    _require_running(session)
    sid = _active_id(session, step_id)
    session.completed_steps.append(sid)
    session.active_steps.remove(sid)
    session.active_timers = [t for t in session.active_timers if t.step_id != sid]
    session.refresh_available()
    if not session.active_steps and session.available_next_steps:
        return start_step(session, next_primary(session))
    if session.current_step == sid:
        session.current_step = session.active_steps[-1] if session.active_steps else None
    return session


def go_to_previous_step(session: CookingSession) -> RecipeInstruction | None:
    """Browse backwards in completion order without changing physical progress."""
    done = session.completed_steps
    cursor = done.index(session.current_step) if session.current_step in done else len(done)
    if cursor == 0:
        raise ValueError("No earlier completed step to display.")
    session.current_step = done[cursor - 1]
    return get_current_step(session)


def return_to_active_step(session: CookingSession) -> RecipeInstruction | None:
    session.current_step = session.active_steps[-1] if session.active_steps else None
    return get_current_step(session)


def finish_session(session: CookingSession) -> CookingSession:
    _require_running(session)
    if set(session.completed_steps) != {s.step_id for s in session.recipe.instructions}:
        raise ValueError("Complete all cooking steps before finishing.")
    session.status = "completed"
    session.current_step = None
    session.refresh_available()
    return session


def start_timer(
    session: CookingSession,
    seconds: float,
    *,
    step_id: int | None = None,
    label: str | None = None,
    now: datetime | None = None,
) -> CookingTimer:
    _require_running(session)
    sid = _active_id(session, step_id)
    if type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0:
        raise ValueError("Timer duration must be a positive number of seconds.")
    timer = CookingTimer(
        step_id=sid, seconds=float(seconds), label=label or f"Step {sid}", running_since=_now(now)
    )
    session.active_timers.append(timer)
    return timer


def check_timers(session: CookingSession, *, now: datetime | None = None) -> list[CookingTimer]:
    """Report each elapsed timer once. The user decides when a step is complete."""
    if session.status != "in_progress":
        return []
    instant = _now(now)
    expired = [t for t in session.active_timers if t.remaining(instant) == 0]
    session.active_timers = [t for t in session.active_timers if t.remaining(instant) > 0]
    return expired


def pause_session(session: CookingSession, *, now: datetime | None = None) -> CookingSession:
    _require_running(session)
    instant = _now(now)
    for timer in session.active_timers:
        timer.seconds = timer.remaining(instant)
        timer.running_since = None
    session.status = "paused"
    session.refresh_available()
    return session


def resume_session(session: CookingSession, *, now: datetime | None = None) -> CookingSession:
    if session.status != "paused":
        raise ValueError("Only a paused session can resume.")
    instant = _now(now)
    for timer in session.active_timers:
        timer.running_since = instant
    session.status = "in_progress"
    session.refresh_available()
    return session


def record_ingredient_use(
    session: CookingSession,
    ingredient: RecipeIngredient | str | int,
    *,
    quantity: object | None = None,
    unit: str | None = None,
    step_id: int | None = None,
) -> None:
    """Log actual use. A step mentioning an ingredient does not imply that it was consumed."""
    _require_running(session)
    sid = _active_id(session, step_id)
    item = _ingredient(session.recipe, ingredient)
    session.ingredients_consumed.append(
        {
            "step_id": sid,
            "ingredient_id": item.ingredient_id,
            "name": item.name,
            "quantity": None if quantity is None else str(quantity),
            "unit": unit,
            "at": _now().isoformat(),
        }
    )


def record_message(session: CookingSession, role: str, content: str) -> None:
    if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
        raise ValueError("Supply a user or assistant message with non-empty text.")
    session.conversation_history.append(
        {"role": role, "content": content.strip(), "at": _now().isoformat()}
    )


def export_cooking_session(session: CookingSession) -> dict:
    return session.model_dump(mode="json")


def restore_cooking_session(data: dict) -> CookingSession:
    return CookingSession.model_validate(data)


def revise_session(session: CookingSession, history: RecipeHistory) -> CookingSession:
    """Rebind an approved revision without losing progress or changing past work."""
    from src.ingestion.step_context import same_step_context

    if (
        history.approved_version != history.current_version
        or history.recipe_id != session.recipe_id
    ):
        raise ValueError("Approve the matching revision before continuing.")
    before, after = session.recipe, history.approved_recipe
    old = {s.step_id: s for s in before.instructions}
    new = {s.step_id: s for s in after.instructions}
    locked = set(session.completed_steps) | {timer.step_id for timer in session.active_timers}
    locked |= {item["step_id"] for item in session.ingredients_consumed}
    locked |= {
        item["step_id"] for item in session.modification_history if item.get("action") == "recovery"
    }
    used = {item["ingredient_id"] for item in session.ingredients_consumed}
    for sid in locked:
        if old[sid] != new.get(sid):
            raise AdaptationIssue(
                "cooking_progress",
                "That would redo completed work or change an active process.",
                "Which changes would you like to make to the remaining steps?",
            )
        used.update(old[sid].ingredient_ids or [])
    for item in before.ingredients:
        if item.ingredient_id in used and item not in after.ingredients:
            raise AdaptationIssue(
                "cooking_progress",
                f"{item.name} is already in use.",
                "Which ingredients have you yet to add?",
            )
    if any(
        sid not in new or old[sid].dependencies != new[sid].dependencies
        for sid in session.active_steps
    ):
        raise AdaptationIssue(
            "cooking_progress",
            "That step is already active. It cannot be removed or reordered.",
            "Which later step would you like to change?",
        )
    if locked and before.equipment != after.equipment:
        raise AdaptationIssue(
            "cooking_progress",
            "Check which equipment is in use before changing the setup.",
            "Which equipment is already in use?",
        )
    data = export_cooking_session(session)
    data.update(
        recipe_version=history.current_version,
        recipe_snapshot=after.model_dump_json(),
        tips_version=None,
        instruction_tips=[tip.model_dump() for tip in session.instruction_tips
                          if tip.step_id in new and same_step_context(before, after, new[tip.step_id])],
    )
    data["modification_history"].append(
        {"action": "adaptation", "version": history.current_version}
    )
    return restore_cooking_session(data)
