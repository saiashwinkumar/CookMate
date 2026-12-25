"""Versioning, graph progress and timer checks."""

import unittest
from datetime import datetime, timedelta, timezone

from src.schemas.cooking import CookingSession
from src.tools.edits import scale_servings
from src.tools.history import RecipeHistory, export_history, restore_history
from src.tools.sessions import (
    check_timers,
    complete_step,
    export_cooking_session,
    finish_session,
    get_available_steps,
    get_current_step,
    go_to_previous_step,
    pause_session,
    record_ingredient_use,
    record_message,
    restore_cooking_session,
    resume_session,
    return_to_active_step,
    start_session,
    start_step,
    start_timer,
)
from tests.fixtures import _version_example


class RecipeHistoryTests(unittest.TestCase):
    def setUp(self):
        self.source, self.plan = _version_example()
        self.history = RecipeHistory(self.source, recipe_id=915)

    def test_snapshot_isolation_and_review(self):
        h = self.history
        self.source.ingredients.clear()
        h.original_recipe.ingredients.clear()
        self.assertEqual(len(h.original_recipe.ingredients), 3)
        self.assertIsNone(h.approved_recipe)
        draft = h.apply_plan(self.plan)
        draft.instructions.clear()
        self.assertEqual(h.current_version, 3)
        self.assertEqual(h.recipe_at(1).ingredients[0].quantity, "300")
        self.assertEqual(h.recipe_at(2).instructions[-1].dependencies, [30])
        self.assertEqual(h.draft_recipe.ingredients[0].name, "tofu")
        self.assertIn("tofu", h.draft_recipe.instructions[0].action)
        self.assertEqual(h.compare()["recipe"]["servings"], {"before": "2", "after": "4"})
        self.assertNotIn("recipe", h.compare(1, 2))
        h.approve(expected_version=3).ingredients.clear()
        self.assertEqual(h.current_version, h.approved_version)
        self.assertEqual(len(h.approved_recipe.ingredients), 2)
        self.assertEqual([e["version"] for e in h.modification_history], [0, 1, 2, 3, 3])

    def test_undo_redo_and_branching(self):
        h = self.history
        h.apply_plan(self.plan)
        h.undo()
        self.assertEqual(h.current_version, 2)
        self.assertEqual(h.redo(), h.recipe_at(3))
        h.undo()
        h.save_draft(scale_servings(h.draft_recipe, 7), "New target")
        self.assertEqual((h.current_version, h.versions[-1]["parent"]), (4, 2))
        with self.assertRaises(ValueError):
            h.redo()
        self.assertEqual(h.recipe_at(3).recipe.servings, "4")
        self.assertEqual(h.undo(), h.recipe_at(2))
        self.assertEqual(h.redo().recipe.servings, "7")

    def test_failed_batch_preserves_redo_and_prior_versions(self):
        h = self.history
        h.apply_plan(self.plan)
        h.undo()
        before = h.draft_recipe
        with self.assertRaises(ValueError):
            h.apply_plan(
                {
                    "requires_clarification": False,
                    "modifications": [
                        {"operation": "scale_servings", "target_servings": 8},
                        {"operation": "remove_ingredient", "ingredient": "greens"},
                    ],
                }
            )
        self.assertEqual(h.draft_recipe, before)
        self.assertEqual(h.modification_history[-1]["action"], "rejected")
        self.assertEqual(len(h.versions), 4)
        self.assertEqual(h.redo(), h.recipe_at(3))

    def test_clarification_and_invalid_graph(self):
        h = self.history
        with self.assertRaises(ValueError):
            h.apply_plan(
                {
                    "requires_clarification": True,
                    "clarification_question": "Which item?",
                    "modifications": [{"operation": "scale_servings", "target_servings": 5}],
                }
            )
        broken = h.draft_recipe
        broken.instructions[0].dependencies = [50]
        with self.assertRaises(ValueError):
            h.save_draft(broken, "Cycle")
        self.assertEqual(h.current_version, 0)

    def test_approval_is_explicit_and_pinned(self):
        h = self.history
        with self.assertRaises(ValueError):
            start_session(h)
        h.approve()
        first = start_session(h)
        h.apply_plan(self.plan)
        with self.assertRaises(ValueError):
            h.approve(expected_version=0)
        with self.assertRaises(ValueError):
            start_session(h)
        h.approve(expected_version=3)
        second = start_session(h)
        self.assertNotEqual(first.session_id, second.session_id)
        self.assertEqual((first.recipe_version, first.recipe.recipe.servings), (0, "2"))
        self.assertEqual((second.recipe_id, second.recipe_version), (915, 3))
        self.assertEqual(len(first.modification_history), 2)
        second.recipe.ingredients.clear()
        self.assertEqual(len(second.recipe.ingredients), 2)


class CookingSessionTests(unittest.TestCase):
    def setUp(self):
        recipe, plan = _version_example()
        history = RecipeHistory(recipe)
        history.apply_plan(plan)
        history.approve()
        self.s = start_session(history)
        self.t = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def test_parallel_tasks_and_join(self):
        s = self.s
        self.assertEqual(s.active_steps, [10])
        self.assertEqual(get_available_steps(s), [20])
        with self.assertRaises(ValueError):
            start_step(s, 30)
        start_step(s, 20)
        self.assertEqual(s.active_steps, [10, 20])
        complete_step(s, 20)
        self.assertEqual(s.active_steps, [10])
        self.assertEqual(get_available_steps(s), [])
        with self.assertRaises(ValueError):
            complete_step(s, 20)
        complete_step(s, 10)
        self.assertEqual(get_current_step(s).step_id, 30)

    def test_reading_back_does_not_undo_or_repeat_work(self):
        s = self.s
        record_ingredient_use(s, "tofu", quantity=300, unit="g")
        record_message(s, "user", "Show the previous step.")
        complete_step(s)
        complete_step(s)
        start_timer(s, 60, now=self.t)
        physical = s.model_dump(exclude={"current_step"})
        self.assertEqual(go_to_previous_step(s).step_id, 20)
        self.assertEqual(go_to_previous_step(s).step_id, 10)
        with self.assertRaises(ValueError):
            complete_step(s)
        self.assertEqual(s.model_dump(exclude={"current_step"}), physical)
        self.assertEqual(return_to_active_step(s).step_id, 30)
        self.assertEqual(len(s.ingredients_consumed), 1)

    def test_timer_pause_restore_and_expiry(self):
        s = self.s
        timer = start_timer(s, 60, now=self.t)
        pause_session(s, now=self.t + timedelta(seconds=15))
        self.assertEqual(timer.remaining(self.t + timedelta(hours=1)), 45)
        with self.assertRaises(ValueError):
            complete_step(s)
        with self.assertRaises(ValueError):
            start_timer(s, 5)
        restored = CookingSession.model_validate_json(s.model_dump_json())
        self.assertEqual(restored, s)
        later = self.t + timedelta(hours=2)
        resume_session(restored, now=later)
        self.assertEqual(get_available_steps(restored), [20])
        self.assertEqual(check_timers(restored, now=later + timedelta(seconds=44)), [])
        expired = check_timers(restored, now=later + timedelta(seconds=45))
        self.assertEqual([t.timer_id for t in expired], [timer.timer_id])
        self.assertEqual(check_timers(restored, now=later + timedelta(seconds=46)), [])
        self.assertEqual(restored.completed_steps, [])
        self.assertEqual(restored.active_steps, [10])

    def test_only_the_completed_steps_timers_are_cleared(self):
        s = self.s
        with self.assertRaises(ValueError):
            start_timer(s, -1)
        with self.assertRaises(ValueError):
            start_timer(s, 90, step_id=30)
        start_timer(s, 90)
        start_step(s, 20)
        other = start_timer(s, 45)
        complete_step(s, 10)
        self.assertEqual(s.active_timers, [other])

    def test_restore_rejects_inconsistent_progress(self):
        data = self.s.model_dump()
        data["completed_steps"] = [30]
        with self.assertRaises(ValueError):
            CookingSession.model_validate(data)
        data["completed_steps"] = []
        data["available_next_steps"] = [50]
        self.assertEqual(CookingSession.model_validate(data).available_next_steps, [20])

    def test_finish_only_after_all_steps(self):
        s = self.s
        with self.assertRaises(ValueError):
            finish_session(s)
        for sid in [10, 20, 30, 50]:
            complete_step(s, sid)
        finish_session(s)
        self.assertEqual(s.status, "completed")
        self.assertEqual(s.completed_steps, [10, 20, 30, 50])
        self.assertEqual(s.active_steps + s.available_next_steps, [])
        with self.assertRaises(ValueError):
            resume_session(s)
        with self.assertRaises(ValueError):
            complete_step(s)


def test_history_roundtrip():
    recipe, plan = _version_example()
    history = RecipeHistory(recipe)
    history.apply_plan(plan)
    print("Original version:", history.current_version)
    serialized = export_history(history)
    restored = restore_history(serialized)
    print("Restored version:", restored.current_version)
    assert history.draft_recipe == restored.draft_recipe
    assert history.current_version == restored.current_version
    assert history.versions == restored.versions
    print("Recipe history restored successfully.")


def test_session_roundtrip():
    recipe, _ = _version_example()
    history = RecipeHistory(recipe)
    history.approve()
    cooking = start_session(history)
    saved_cooking = export_cooking_session(cooking)
    restored_cooking = restore_cooking_session(saved_cooking)
    assert cooking.session_id == restored_cooking.session_id
    assert cooking.current_step == restored_cooking.current_step
    assert cooking.recipe == restored_cooking.recipe
    assert cooking.active_steps == restored_cooking.active_steps
    print("Cooking session restored successfully.")
