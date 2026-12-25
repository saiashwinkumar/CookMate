"""Cooking progress and timers bound to an approved recipe snapshot."""

from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import Field, field_validator, model_validator

from cookmate_schema import RecipeSchemaModel, StructuredRecipe
from src.utils.clock import _now


class CookingIntent(RecipeSchemaModel):
    """Free text can request information or report a problem, never authorize actions."""

    intent: Literal["question", "problem", "adaptation"]


class CookingAnswer(RecipeSchemaModel):
    answer: str
    source_numbers: list[int]


class RecoveryAssessment(RecipeSchemaModel):
    """Feasible options in preference order, or a reason to ask for more detail."""

    options: list[str] = Field(max_length=3)
    reason: str
    source_numbers: list[int]


class CookingTimer(RecipeSchemaModel):
    timer_id: str = Field(default_factory=lambda: uuid4().hex)
    step_id: int
    label: str
    seconds: float = Field(ge=0, allow_inf_nan=False)
    running_since: datetime | None

    @field_validator("running_since", mode="before")
    @classmethod
    def restore_timestamp(cls, value):
        """Accept the timezone-aware ISO timestamp from a serialized graph turn."""
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        return _now(value) if value is not None else None

    def remaining(self, now: datetime | None = None) -> float:
        if self.running_since is None:
            return self.seconds
        elapsed = (_now(now) - self.running_since).total_seconds()
        return max(0.0, self.seconds - max(0.0, elapsed))


class CookingSession(RecipeSchemaModel):
    session_id: str = Field(default_factory=lambda: uuid4().hex, frozen=True)
    recipe_id: int | str = Field(frozen=True)
    recipe_version: int = Field(ge=0, frozen=True)
    recipe_snapshot: str = Field(frozen=True, repr=False)
    status: Literal["in_progress", "paused", "completed"] = "in_progress"
    current_step: int | None = None
    completed_steps: list[int] = Field(default_factory=list)
    active_steps: list[int] = Field(default_factory=list)
    available_next_steps: list[int] = Field(default_factory=list)
    active_timers: list[CookingTimer] = Field(default_factory=list)
    ingredients_consumed: list[dict] = Field(default_factory=list)
    modification_history: list[dict] = Field(default_factory=list)
    conversation_history: list[dict] = Field(default_factory=list)

    @property
    def recipe(self) -> StructuredRecipe:
        return StructuredRecipe.model_validate_json(self.recipe_snapshot)

    def refresh_available(self) -> None:
        busy = set(self.active_steps + self.completed_steps)
        done = set(self.completed_steps)
        self.available_next_steps = (
            [
                step.step_id
                for step in self.recipe.instructions
                if step.step_id not in busy and done.issuperset(step.dependencies)
            ]
            if self.status == "in_progress"
            else []
        )

    @model_validator(mode="after")
    def check_progress(self):
        # Recheck saved progress against the pinned graph, including the completion order.
        deps = {s.step_id: set(s.dependencies) for s in self.recipe.instructions}
        if not deps:
            raise ValueError("A cooking session needs at least one instruction.")
        done = set()
        for sid in self.completed_steps:
            if sid in done or sid not in deps or not deps[sid] <= done:
                raise ValueError(f"Invalid completion order at step {sid}.")
            done.add(sid)
        active = set(self.active_steps)
        if len(active) != len(self.active_steps) or active & done:
            raise ValueError("Active steps must be unique and unfinished.")
        if any(sid not in deps or not deps[sid] <= done for sid in active):
            raise ValueError("An active step is blocked or unknown.")
        if self.current_step is not None and self.current_step not in done | active:
            raise ValueError("The displayed step is neither active nor completed.")
        if self.status == "completed" and done != set(deps):
            raise ValueError("A finished session cannot contain unfinished work.")
        for timer in self.active_timers:
            if timer.step_id not in active or (timer.running_since is None) != (
                self.status == "paused"
            ):
                raise ValueError("A timer must belong to active work and follow the session state.")
        self.refresh_available()
        return self
