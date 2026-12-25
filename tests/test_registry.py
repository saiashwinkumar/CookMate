"""Registry validation, stable ordering, rollback and intermediate snapshots."""

import unittest
from unittest.mock import Mock, patch

from cookmate_schema import RecipeIngredient
from src.agents.review import AgentTools
from src.schemas.modifications import AdjustQuantity, SetTimeLimit, UpdateQuantity
from src.schemas.review import AgentDecision, _ReviewReply, initialise_agent_state
from src.tools.history import RecipeHistory
from src.tools.ingredients import _ingredient
from src.tools.registry import TOOL_REGISTRY
from src.workflows.review import agent_turn, begin_recipe_review, execute_plan
from tests.fixtures import _version_example


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.recipe, plan = _version_example()
        self.scale, self.remove, self.swap = plan.modifications
        self.total = UpdateQuantity(
            operation="update_ingredient_quantity", ingredient="paneer", quantity="75", unit="g"
        )
        self.half = AdjustQuantity(operation="adjust_quantity", ingredient="paneer", factor="1/2")
        self.s = initialise_agent_state()
        begin_recipe_review(self.s, self.recipe)

    def decision(self, *edits):
        return AgentDecision(
            intent="modify_recipe", operations=list(edits), requires_clarification=False
        )

    def test_registry_lookup_and_batch_total(self):
        # The requested absolute amount comes first in the model output.
        decision = self.decision(self.total, self.scale)
        tool = Mock(wraps=TOOL_REGISTRY["update_ingredient_quantity"])
        with patch.dict(TOOL_REGISTRY, update_ingredient_quantity=tool):
            update = execute_plan(self.s, decision)
        tool.assert_called_once()
        self.assertEqual(
            tool.call_args.kwargs, {"ingredient": "paneer", "quantity": "75", "unit": "g"}
        )
        self.assertEqual(tool.call_args.args[0].recipe.servings, "4")
        self.assertEqual(
            [r["tool"] for r in update["tool_results"]],
            ["scale_servings", "update_ingredient_quantity"],
        )
        self.assertEqual([r["version"] for r in update["tool_results"]], [1, 2])
        self.assertEqual(
            [r.ingredients[0].quantity for r in update["intermediate_recipes"]], ["300", "75"]
        )
        self.assertEqual(
            [r.ingredients[0].quantity for r in update["recipe_versions"]], ["150", "300", "75"]
        )
        self.assertEqual(self.s["recipe_versions"], [self.recipe])
        self.s.update(update)
        self.s["intermediate_recipes"][0].ingredients.clear()
        self.assertEqual(self.s["recipe_history"].recipe_at(1).ingredients[0].quantity, "300")
        self.assertEqual(self.s["recipe_versions"][1].ingredients[0].quantity, "300")
        self.assertEqual(self.s["draft_recipe"].ingredients[0].quantity, "75")
        agent_turn(self.s, "undo")
        self.assertEqual(self.s["draft_recipe"].ingredients[0].quantity, "300")

    def test_same_pipeline_for_history_and_agent(self):
        history = RecipeHistory(self.recipe)
        direct = history.apply_plan(self.decision(self.total, self.scale).as_plan())
        update = execute_plan(self.s, self.decision(self.total, self.scale))
        self.assertEqual(direct, update["draft_recipe"])
        self.assertEqual(history.recipe_at(1), update["intermediate_recipes"][0])

    def test_dependencies_before_and_after_replacement(self):
        future = self.total.model_copy(update={"ingredient": "tofu"})
        after = execute_plan(self.s, self.decision(future, self.swap))
        self.assertEqual(
            [r["tool"] for r in after["tool_results"]],
            ["substitute_ingredient", "update_ingredient_quantity"],
        )
        self.assertEqual(_ingredient(after["draft_recipe"], "tofu").quantity, "75")
        before = execute_plan(self.s, self.decision(self.swap, self.half))
        self.assertEqual(
            [r["tool"] for r in before["tool_results"]],
            ["adjust_quantity", "substitute_ingredient"],
        )
        self.assertEqual(_ingredient(before["draft_recipe"], "tofu").quantity, "75")

    def test_entire_plan_is_checked_before_dispatch(self):
        alias = self.remove.model_copy(update={"ingredient": "onions"})
        tests = [
            ("Duplicate", [self.remove, alias]),
            ("Duplicate", [self.half, self.half]),
            ("Conflicting", [self.total, self.total.model_copy(update={"quantity": "10"})]),
            ("absolute", [self.total, self.half]),
            ("remove", [self.remove, self.half.model_copy(update={"ingredient": "onions"})]),
            ("Conflicting", [self.swap, self.swap.model_copy(update={"replacement": "tempeh"})]),
            ("existing", [self.swap.model_copy(update={"replacement": "greens"})]),
            ("Unknown", [self.total.model_copy(update={"ingredient": "unlisted"})]),
            ("unit", [self.total.model_copy(update={"unit": "unrelated"})]),
            ("Unsupported", [SetTimeLimit(operation="set_time_limit", duration="20 minutes")]),
            (
                "Circular",
                [
                    self.swap.model_copy(update={"original": "tempeh"}),
                    self.swap.model_copy(update={"original": "tofu", "replacement": "tempeh"}),
                ],
            ),
        ]
        tool = Mock(wraps=TOOL_REGISTRY["scale_servings"])
        with patch.dict(TOOL_REGISTRY, scale_servings=tool):
            for reason, operations in tests:
                with (
                    self.subTest(operations=operations),
                    self.assertRaisesRegex(ValueError, reason),
                ):
                    execute_plan(self.s, self.decision(self.scale, *operations))
            tool.assert_not_called()
        self.assertEqual(self.s["recipe_versions"], [self.recipe])
        self.assertEqual(self.s["tool_results"], [])

    def test_late_tool_failure_is_atomic(self):
        def broken(recipe, ingredient, quantity, unit=None):
            # Keep graph references valid so the consistency report is the failing check.
            for step in recipe.instructions:
                step.ingredient_ids = []
            recipe.ingredients.clear()
            return recipe

        with patch.dict(TOOL_REGISTRY, update_ingredient_quantity=broken):
            with self.assertRaisesRegex(ValueError, "No ingredients"):
                execute_plan(self.s, self.decision(self.scale, self.total))
        self.assertEqual(self.s["recipe_history"].current_version, 0)
        self.assertEqual(self.s["recipe_history"].draft_recipe, self.recipe)
        self.assertEqual(self.s["recipe_versions"], [self.recipe])
        self.assertEqual(self.s["intermediate_recipes"], [])
        self.assertEqual(self.s["tool_results"], [])

    def test_no_op_has_a_result_and_snapshot_without_duplicate_version(self):
        same = self.scale.model_copy(update={"target_servings": 2})
        update = execute_plan(self.s, self.decision(same, self.total))
        self.assertEqual([r["version"] for r in update["tool_results"]], [0, 1])
        self.assertEqual(len(update["intermediate_recipes"]), 2)
        self.assertEqual(len(update["recipe_versions"]), 2)
        self.assertEqual(update["tool_results"][0]["changes"], {})

    def test_questions_and_unresolved_plans_never_run(self):
        pending = AgentDecision(
            intent="clarify",
            operations=[self.scale],
            requires_clarification=True,
            clarification_question="How much should I use?",
        )
        with self.assertRaisesRegex(ValueError, "Unresolved"):
            execute_plan(self.s, pending)
        with self.assertRaisesRegex(ValueError, "No executable"):
            execute_plan(self.s, AgentDecision(intent="ask_question", requires_clarification=False))
        self.assertEqual(self.s["draft_recipe"], self.recipe)

    def test_both_clause_orders_give_the_same_final_total(self):
        self.recipe.ingredients.append(
            RecipeIngredient(
                ingredient_id=4,
                name="oil",
                quantity="3",
                unit="tablespoons",
                preparation_state=None,
                optionality=False,
            )
        )
        self.recipe.instructions[0].ingredient_ids.append(4)
        self.recipe.instructions[0].action = "Heat the oil and brown the paneer."
        relative = self.half.model_copy(update={"ingredient": "oil"})
        for request in (
            "Use only one tablespoon of oil in total and make it for four.",
            "Increase the servings to four and use only one tablespoon of oil in total.",
        ):
            with self.subTest(request=request):
                state = initialise_agent_state()
                begin_recipe_review(state, self.recipe)
                tools = AgentTools()
                tools._chat = Mock(
                    return_value=_ReviewReply(
                        decision=self.decision(relative, self.scale)
                    ).model_dump_json()
                )
                agent_turn(state, request, tools=tools)
                self.assertEqual(
                    [s.ingredients[-1].quantity for s in state["intermediate_recipes"]], ["6", "1"]
                )
                self.assertEqual(state["draft_recipe"].ingredients[-1].unit, "tablespoons")

    def test_explicit_total_overrides_a_guessed_multiplier(self):
        tools = AgentTools()
        tools._chat = Mock(
            return_value=_ReviewReply(
                decision=self.decision(self.half, self.scale)
            ).model_dump_json()
        )
        agent_turn(self.s, "Use 75 g of paneer in total and make it for four.", tools=tools)
        tools._chat.assert_called_once()
        self.assertEqual(self.s["draft_recipe"].ingredients[0].quantity, "75")
        self.assertEqual(self.s["modification_plan"][-1]["operation"], "update_ingredient_quantity")
