"""Version snapshots, atomic edit batches, undo, redo and approval."""

from copy import deepcopy
from datetime import datetime, timezone
from uuid import uuid4

from cookmate_schema import StructuredRecipe
from src.schemas.modifications import ModificationPlan, SubstituteIngredient
from src.schemas.review import AgentDecision
from src.tools.edits import _substitution_notes, compare_recipes
from src.tools.registry import _registered_tool, _tool_arguments, validate_plan
from src.tools.validation import ScalingReviewRequired, validate_modified_recipe


class RecipeHistory:
    """One editing interaction. Snapshots are immutable JSON strings, indexed by version."""

    def __init__(
        self, extracted_recipe: StructuredRecipe | dict, recipe_id: int | str | None = None
    ) -> None:
        original = StructuredRecipe.from_recipe(extracted_recipe)
        self.recipe_id = recipe_id if recipe_id is not None else uuid4().hex
        self._snapshots = [self._snapshot(original)]
        self._parents = [None]
        self._current = 0
        self._approved = None
        self._redo = []
        self._events = []
        self._log("original")

    @staticmethod
    def _snapshot(recipe: StructuredRecipe) -> str:
        # Validate the complete nested data, including any edits made after construction.
        return StructuredRecipe.model_validate(recipe.model_dump(warnings=False)).model_dump_json()

    def _log(self, action: str, **details) -> None:
        self._events.append(
            {
                "action": action,
                "version": self._current,
                "at": datetime.now(timezone.utc).isoformat(),
                **deepcopy(details),
            }
        )

    @property
    def current_version(self) -> int:
        return self._current

    @property
    def approved_version(self) -> int | None:
        return self._approved

    @property
    def modification_history(self) -> list[dict]:
        return deepcopy(self._events)

    @property
    def versions(self) -> list[dict]:
        return [
            {
                "version": n,
                "parent": parent,
                "selected": n == self._current,
                "status": "immutable" if n == 0 else "approved" if n == self._approved else "draft",
            }
            for n, parent in enumerate(self._parents)
        ]

    def recipe_at(self, version: int) -> StructuredRecipe:
        if type(version) is not int or not 0 <= version < len(self._snapshots):
            raise ValueError(f"Unknown recipe version {version!r}.")
        return StructuredRecipe.model_validate_json(self._snapshots[version])

    @property
    def original_recipe(self) -> StructuredRecipe:
        return self.recipe_at(0)

    @property
    def draft_recipe(self) -> StructuredRecipe:
        return self.recipe_at(self._current)

    @property
    def approved_recipe(self) -> StructuredRecipe | None:
        return None if self._approved is None else self.recipe_at(self._approved)

    def compare(self, before: int = 0, after: int | None = None) -> dict:
        return compare_recipes(
            self.recipe_at(before), self.recipe_at(self._current if after is None else after)
        )

    def _stage(self, before, candidate, operation, notes):
        snapshot = self._snapshot(candidate)
        checked = StructuredRecipe.model_validate_json(snapshot)
        report = validate_modified_recipe(checked)
        if not report["valid"]:
            raise ValueError(" ".join(report["errors"]))
        if before == checked:
            raise ValueError("This edit would not change the recipe.")
        return snapshot, {
            "operation": operation,
            "changes": compare_recipes(before, checked),
            "warnings": report["warnings"] + notes,
            "notes": notes,
        }

    def _commit(self, staged):
        self._redo.clear()
        for snapshot, details in staged:
            parent = self._current
            self._current = len(self._snapshots)
            self._snapshots.append(snapshot)
            self._parents.append(parent)
            self._log("edit", parent=parent, **details)
        return self.draft_recipe

    def save_draft(self, recipe: StructuredRecipe | dict, description: str) -> StructuredRecipe:
        """Record a reviewed manual edit or the result of another tool."""
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Describe the edit for the modification history.")
        candidate = StructuredRecipe.from_recipe(recipe)
        operation = {"operation": "manual", "description": description.strip()}
        return self._commit([self._stage(self.draft_recipe, candidate, operation, [])])

    def apply_plan(
        self,
        plan: ModificationPlan | AgentDecision | dict,
        *,
        tool_results: list[dict] | None = None,
    ) -> StructuredRecipe:
        """Run the entire checked plan on isolated copies. Publish only after every step passes."""
        before = self.draft_recipe
        staged, results = [], []
        operation = None
        version = self.current_version
        try:
            edits = validate_plan(before, plan)
            for edit in edits:
                operation = edit.model_dump(exclude_none=True)
                tool = _registered_tool(edit)
                arguments = _tool_arguments(edit)
                output = tool(before.model_copy(deep=True), **arguments)
                if not isinstance(output, StructuredRecipe):
                    raise ValueError(f"{edit.operation} did not return a structured recipe.")
                candidate = StructuredRecipe.model_validate(output.model_dump(warnings=False))
                if not candidate.instructions:
                    raise ValueError("The changes would remove all instructions.")
                changes, notes = {}, []
                if candidate != before:
                    if isinstance(edit, SubstituteIngredient):
                        notes = _substitution_notes(before, **arguments)
                    snapshot, details = self._stage(before, candidate, operation, notes)
                    staged.append((snapshot, details))
                    changes = details["changes"]
                    version = len(self._snapshots) + len(staged) - 1
                else:
                    report = validate_modified_recipe(candidate)
                    if not report["valid"]:
                        raise ValueError(" ".join(report["errors"]))
                results.append(
                    {
                        "tool": edit.operation,
                        "arguments": arguments,
                        "status": "success",
                        "recipe_id": self.recipe_id,
                        "version": version,
                        "changes": changes,
                    }
                )
                before = candidate
        except (ValueError, TypeError, RuntimeError) as exc:
            self._log("rejected", operation=operation, error=str(exc))
            if isinstance(exc, ScalingReviewRequired):
                raise
            raise ValueError(str(exc)) from exc

        draft = self._commit(staged) if staged else self.draft_recipe
        if tool_results is not None:
            tool_results.extend(results)
        return draft

    def undo(self) -> StructuredRecipe:
        if self._current == 0:
            raise ValueError("Already at V0.")
        self._redo.append(self._current)
        self._current = self._parents[self._current]
        self._log("undo", from_version=self._redo[-1])
        return self.draft_recipe

    def redo(self) -> StructuredRecipe:
        if not self._redo:
            raise ValueError("No edit to redo on this branch.")
        previous = self._current
        self._current = self._redo.pop()
        self._log("redo", from_version=previous)
        return self.draft_recipe

    def approve(self, expected_version: int | None = None) -> StructuredRecipe:
        """Pass the version shown to the user to guard against approving a newer edit."""
        if expected_version is not None and expected_version != self._current:
            raise ValueError("The draft changed. Review the selected version before approving.")
        report = validate_modified_recipe(self.draft_recipe)
        if not report["valid"]:
            raise ValueError(" ".join(report["errors"]))
        self._approved = self._current
        self._log("approved")
        return self.approved_recipe


def export_history(h: RecipeHistory) -> dict:
    return {
        "recipe_id": h.recipe_id,
        "snapshots": list(h._snapshots),
        "parents": list(h._parents),
        "current": h.current_version,
        "approved": h.approved_version,
        "redo": list(h._redo),
        "events": h.modification_history,
    }


def restore_history(data: dict) -> RecipeHistory:
    original = StructuredRecipe.model_validate_json(data["snapshots"][0])
    h = RecipeHistory(original, recipe_id=data["recipe_id"])
    h._snapshots = list(data["snapshots"])
    h._parents = list(data["parents"])
    h._current = data["current"]
    h._approved = data["approved"]
    h._redo = list(data["redo"])
    h._events = deepcopy(data["events"])
    return h
