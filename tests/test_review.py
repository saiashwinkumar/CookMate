"""Review, pending edits and clarification across multiple turns."""

import json
import random
import unittest
from copy import deepcopy
from unittest.mock import Mock, patch

import ollama
from pydantic import ValidationError

from src.agents.review import (
    AgentTools,
    _simple_reply,
    decide_recipe_intent,
    plan_user_request,
)
from src.schemas.modifications import (
    AdaptDiet,
    RemoveIngredient,
    ScaleServings,
    SetTimeLimit,
)
from src.schemas.review import AgentDecision, _ReviewReply, initialise_agent_state
from src.tools.edits import adjust_quantity
from src.tools.summary import get_recipe_summary
from src.tools.validation import validate_modified_recipe
from src.workflows.review import (
    _summary,
    agent_turn,
    begin_recipe_review,
    recommend_recipe,
)
from tests.fixtures import _version_example


class AgentReviewTests(unittest.TestCase):
    def setUp(self):
        self.s = initialise_agent_state()
        self.recipe, self.plan = _version_example()
        self.tools = Mock(spec=AgentTools)
        self.tools.recommend.return_value = ("first", self.recipe)
        self.tools.interpret.return_value = self.edit_reply(*self.plan.modifications)

    def edit_reply(self, *ops, question=None, constraints=None):
        return _ReviewReply(
            decision=AgentDecision(
                intent="clarify" if question else "modify_recipe",
                operations=list(ops),
                constraints=constraints or [],
                requires_clarification=bool(question),
                clarification_question=question,
            )
        )

    def turn(self, message):
        return agent_turn(self.s, message, tools=self.tools)

    def test_random_recommendation_and_summary(self):
        other = self.recipe.model_copy(deep=True)
        other.recipe.name = "Another dish"
        if "cooking_time" in type(other.recipe).model_fields:
            other.recipe.cooking_time = "25–30 minutes"
        else:
            # An existing notebook kernel may still have the earlier schema loaded.
            other.recipe.remarks.append("Time: 25–30 minutes")
        other.recipe.difficulty = "Easy"
        pool = [self.recipe, other]
        tools = AgentTools(recipes=pool)
        with (
            patch.object(random, "choice", return_value=other) as choose,
            patch.object(ollama.Client, "chat") as chat,
            patch.object(ollama, "embed") as embed,
        ):
            update = recommend_recipe(self.s, tools=tools)
            choose.assert_called_once_with(pool)
            chat.assert_not_called()
            embed.assert_not_called()
        self.assertEqual(self.s["status"], "initialising")
        self.assertEqual(self.s["conversation_history"], [])
        self.assertEqual(self.s["seen_recipe_ids"], [])
        self.s.update(update)
        self.assertEqual(
            get_recipe_summary(self.s["draft_recipe"]),
            {
                "recipe_name": other.recipe.name,
                "ingredients": [i.name for i in other.ingredients],
                "servings": other.recipe.servings,
                "difficulty": "Easy",
                "cooking_time": "25–30 minutes",
            },
        )
        self.assertIn("25–30 minutes", self.s["response"])
        self.assertNotIn(other.instructions[0].action, self.s["response"])
        self.assertEqual(
            self.s["conversation_history"], [{"role": "assistant", "content": self.s["response"]}]
        )
        self.assertEqual(self.s["recipe_versions"], [other])
        self.assertIsNone(self.s["approved_recipe"])
        self.s["draft_recipe"].ingredients.clear()
        self.assertTrue(other.ingredients)
        self.assertEqual(self.s["original_recipe"], other)
        self.s["original_recipe"].ingredients.clear()
        self.assertEqual(self.s["recipe_versions"][0], other)
        self.assertEqual(self.s["recipe_history"].draft_recipe, other)

    def test_summary_preserves_unknown_time(self):
        self.recipe.instructions[0].duration = "5 minutes"
        summary = get_recipe_summary(self.recipe)
        self.assertIsNone(summary["cooking_time"])
        self.assertIsNone(summary["difficulty"])
        self.assertIn("Cooking time — Not stated", _summary(self.recipe))
        self.recipe.recipe.remarks.append("Time: 35 minutes")
        self.assertEqual(get_recipe_summary(self.recipe)["cooking_time"], "35 minutes")

    def test_different_recipe_resets_only_recipe_work(self):
        other = self.recipe.model_copy(deep=True)
        other.recipe.name = "Another dish"
        tools = AgentTools(recipes=[self.recipe, other])
        sid = self.s["session_id"]
        with patch.object(random, "choice", side_effect=lambda candidates: candidates[0]) as choose:
            first = agent_turn(self.s, "Suggest a recipe", tools=tools)
            self.s.update(
                status="awaiting_clarification",
                pending_request={"question": "Which one?"},
                modification_plan=[{"operation": "pending"}],
                tool_results=[{"tool": "plan"}],
            )
            second = agent_turn(self.s, "different recipe", tools=tools)
            choose.assert_called_with([other])
        self.assertEqual(self.s["session_id"], sid)
        self.assertEqual(
            [m["content"] for m in self.s["conversation_history"] if m["role"] == "assistant"],
            [first, second],
        )
        self.assertEqual(self.s["status"], "reviewing")
        self.assertEqual(self.s["recipe_versions"], [other])
        self.assertEqual(self.s["recipe_version"], 0)
        self.assertEqual(self.s["tool_results"], [])
        self.assertEqual(self.s["modification_plan"], [])
        self.assertIsNone(self.s["pending_request"])
        self.assertIn("All available recipes", agent_turn(self.s, "another recipe", tools=tools))
        self.assertEqual(self.s["draft_recipe"], other)
        agent_turn(self.s, "approve", tools=tools)
        self.assertEqual(self.s["cooking_session"].recipe, other)

    def test_empty_pool(self):
        with self.assertRaisesRegex(ValueError, "No recipes"):
            recommend_recipe(self.s, tools=AgentTools(recipes=[]))
        self.assertEqual(self.s["recipe_versions"], [])
        self.assertEqual(self.s["status"], "initialising")

    def test_fresh_sessions_and_snapshots(self):
        other = initialise_agent_state()
        self.turn("Suggest dinner")
        self.assertNotEqual(self.s["session_id"], other["session_id"])
        self.assertEqual(other["conversation_history"], [])
        self.assertEqual(other["recipe_versions"], [])
        self.s["draft_recipe"].ingredients.clear()
        self.assertEqual(self.s["original_recipe"], self.recipe)
        self.assertEqual(self.s["recipe_versions"][0], self.recipe)
        self.assertEqual(self.s["recipe_history"].draft_recipe, self.recipe)

    def test_batch_question_approval_and_handoff(self):
        self.turn("Suggest dinner")
        self.turn("Make it for four, remove onions and replace paneer with tofu")
        self.assertEqual(self.s["recipe_version"], 3)
        self.assertEqual(len(self.s["recipe_versions"]), 4)
        self.assertEqual(self.s["original_recipe"], self.recipe)
        self.assertIn("ingredients", self.s["tool_results"][-1]["changes"])
        self.tools.interpret.return_value = _ReviewReply(
            decision=AgentDecision(intent="ask_question", requires_clarification=False),
            answer=self.s["draft_recipe"].recipe.servings,
        )
        self.assertEqual(self.turn("How many does it serve now?"), "4")
        self.turn("approve")
        cooking = self.s["cooking_session"]
        self.assertEqual(self.s["status"], "approved")
        self.assertEqual(cooking.session_id, self.s["session_id"])
        self.assertEqual(cooking.recipe_version, 3)
        self.assertEqual(cooking.conversation_history, self.s["conversation_history"])
        self.assertEqual(cooking.recipe, self.s["approved_recipe"])
        self.s["draft_recipe"].ingredients.clear()
        self.assertTrue(cooking.recipe.ingredients)
        with self.assertRaises(ValueError):
            self.turn("undo")

    def test_pending_request_survives_a_question_and_cannot_be_approved(self):
        self.turn("Suggest dinner")
        first, _, last = self.plan.modifications
        self.tools.interpret.return_value = self.edit_reply(
            first,
            question="What should replace the paneer?",
            constraints=["Avoid the original ingredient"],
        )
        self.turn("Make it for four and replace the paneer")
        self.assertEqual(self.s["status"], "awaiting_clarification")
        self.assertEqual(self.s["draft_recipe"], self.recipe)
        self.turn("approve")
        self.assertIsNone(self.s["approved_recipe"])
        self.tools.interpret.return_value = _ReviewReply(
            decision=AgentDecision(intent="ask_question", requires_clarification=False),
            answer="The current draft serves two.",
        )
        self.assertIn("Still pending", self.turn("How many does it serve?"))
        self.tools.interpret.return_value = self.edit_reply(last)
        self.turn("tofu")
        self.assertEqual(self.s["decision"].operations, [first, last])
        self.assertEqual(self.s["decision"].constraints, ["Avoid the original ingredient"])
        self.assertEqual(self.s["recipe_version"], 2)
        self.assertEqual(self.s["draft_recipe"].recipe.servings, "4")
        self.assertEqual(self.s["draft_recipe"].ingredients[0].name, "tofu")
        self.assertIsNone(self.s["pending_request"])

    def test_failed_second_edit_is_atomic(self):
        self.turn("Suggest dinner")
        self.tools.interpret.return_value = self.edit_reply(
            self.plan.modifications[0],
            RemoveIngredient(operation="remove_ingredient", ingredient="greens"),
        )
        self.assertIn("unchanged", self.turn("Scale and remove a required ingredient"))
        self.assertEqual(self.s["status"], "reviewing")
        self.assertEqual(self.s["recipe_versions"], [self.recipe])
        self.assertEqual(self.s["draft_recipe"], self.recipe)
        self.assertIn("error", self.s["tool_results"][-1])
        self.assertIsNone(self.s["approved_recipe"])

    def test_switch_resets_work_and_close_is_terminal(self):
        self.turn("Suggest dinner")
        self.turn("Scale to four, omit onions and substitute tofu for paneer")
        self.turn("undo")
        self.assertEqual(self.s["recipe_version"], 2)
        self.turn("redo")
        self.assertEqual(self.s["recipe_version"], 3)
        self.tools.interpret.return_value = self.edit_reply(question="Which one?")
        self.turn("Replace that")
        other = self.recipe.model_copy(deep=True)
        other.recipe.name = "Another dish"
        self.tools.recommend.return_value = ("second", other)
        self.turn("different recipe")
        self.tools.recommend.assert_called_with("Suggest dinner", ["first"])
        self.assertIsNone(self.s["pending_request"])
        self.assertEqual(self.s["recipe_versions"], [other])
        self.assertEqual(self.s["modification_plan"], [])
        self.assertEqual(self.s["recipe_version"], 0)
        self.turn("end")
        self.assertEqual(self.s["status"], "ended")
        with self.assertRaises(ValueError):
            self.turn("approve")

    def test_one_call_for_question_and_one_for_the_requested_substitution(self):
        begin_recipe_review(self.s, self.recipe)
        tools = AgentTools()
        tools._chat = Mock(
            side_effect=[
                _ReviewReply(
                    decision=AgentDecision(intent="ask_question", requires_clarification=False),
                    answer="That swap is possible.",
                ).model_dump_json(),
                self.edit_reply(self.plan.modifications[-1]).model_dump_json(),
            ]
        )
        response = agent_turn(self.s, "Can I replace paneer with tofu?", tools=tools)
        self.assertEqual(response, "That swap is possible.")
        self.assertEqual(tools._chat.call_count, 1)
        self.assertTrue(tools._chat.call_args.args[1]["read_only"])
        self.assertEqual(self.s["recipe_versions"], [self.recipe])
        self.assertEqual(self.s["tool_results"], [])
        agent_turn(self.s, "Replace paneer with tofu", tools=tools)
        self.assertEqual(tools._chat.call_count, 2)
        self.assertEqual(self.s["intent"], "modify_recipe")
        self.assertEqual(self.s["recipe_version"], 1)
        self.assertEqual(self.s["draft_recipe"].ingredients[0].name, "tofu")

    def test_read_only_even_when_the_model_proposes_an_edit(self):
        begin_recipe_review(self.s, self.recipe)
        for message in (
            "Could I omit the garnish",
            "Is it possible to serve more?",
            "What if we used tofu?",
            "Would a substitution work?",
        ):
            with self.subTest(message=message):
                self.turn(message)
                self.assertEqual(self.s["intent"], "ask_question")
                self.assertEqual(self.s["decision"].operations, [])
                self.assertEqual(self.s["recipe_version"], 0)
                self.assertEqual(self.s["tool_results"], [])

    def test_decision_contract_and_invalid_output(self):
        from src.schemas.cooking import ADVICE_INTENTS, CHANGE_INTENTS

        intents = AgentDecision.model_json_schema()["properties"]["intent"]["enum"]
        self.assertEqual(
            set(intents),
            {
                *ADVICE_INTENTS,
                *CHANGE_INTENTS,
                "modify_recipe",
                "ask_question",
                "clarify",
                "recommend_another",
                "approve_recipe",
                "end_session",
            },
        )
        for intent in ("ask_question", "approve_recipe", "end_session", "recommend_another"):
            with self.assertRaises(ValidationError):
                AgentDecision(
                    intent=intent, operations=self.plan.modifications, requires_clarification=False
                )
        with self.assertRaises(ValidationError):
            AgentDecision(intent="clarify", requires_clarification=True)
        with self.assertRaises(ValidationError):
            AgentDecision(intent="modify_recipe", requires_clarification=False)
        begin_recipe_review(self.s, self.recipe)
        tools = AgentTools()
        tools._chat = Mock(return_value='{"decision":{"intent":"modify_recipe","operations":[]}}')
        self.assertIn("validate", agent_turn(self.s, "Change it", tools=tools))
        tools._chat.assert_called_once()
        self.assertIsNone(self.s["decision"])
        self.assertEqual(self.s["recipe_version"], 0)

    def test_indirect_constraints_and_preview_do_not_edit(self):
        begin_recipe_review(self.s, self.recipe)
        tools = AgentTools()
        tools._chat = Mock()
        before = deepcopy(self.s["conversation_history"])
        for text, operation, constraint in [
            (
                "There are nine of us",
                ScaleServings(operation="scale_servings", target_servings=9),
                "9 diners",
            ),
            (
                "A guest avoids dairy",
                AdaptDiet(operation="adapt_diet", requirement="A guest avoids dairy"),
                "A guest avoids dairy",
            ),
            (
                "I have 17 minutes",
                SetTimeLimit(operation="set_time_limit", duration="17 minutes"),
                "17 minutes",
            ),
        ]:
            tools._chat.return_value = self.edit_reply(
                operation, constraints=[constraint]
            ).model_dump_json()
            decision = decide_recipe_intent(self.s, text, tools=tools)
            self.assertEqual(decision.operations, [operation])
            self.assertEqual(decision.constraints, [constraint])
            self.assertEqual(tools._chat.call_args.args[1]["message"], text)
        self.assertEqual(self.s["conversation_history"], before)
        self.assertEqual(self.s["recipe_version"], 0)
        self.assertIsNone(self.s["decision"])
        self.assertIn("unchanged", agent_turn(self.s, text, tools=tools))
        self.assertEqual(self.s["recipe_version"], 0)

    def test_clarify_missing_or_guessed_arguments_before_any_edit(self):
        begin_recipe_review(self.s, self.recipe)
        first, _, last = self.plan.modifications
        self.tools.interpret.return_value = self.edit_reply(first, last)
        self.turn("Scale to four and replace the paneer")
        self.assertEqual(self.s["decision"].intent, "clarify")
        self.assertEqual(self.s["decision"].operations, [first])
        self.assertEqual(self.s["recipe_version"], 0)
        self.assertIsNotNone(self.s["pending_request"])
        self.turn("cancel")
        self.tools.interpret.return_value = self.edit_reply(
            question="Omit or replace it?", constraints=["onions unavailable"]
        )
        self.turn("I have run out of onions")
        self.assertEqual(self.s["pending_request"]["constraints"], ["onions unavailable"])
        self.assertEqual(self.s["draft_recipe"], self.recipe)

    def test_partial_model_reply_keeps_only_complete_operations(self):
        begin_recipe_review(self.s, self.recipe)
        tools = AgentTools()
        first = self.plan.modifications[0]
        tools._chat = Mock(
            return_value=json.dumps(
                {
                    "decision": {
                        "intent": "modify_recipe",
                        "operations": [
                            first.model_dump(),
                            {
                                "operation": "substitute_ingredient",
                                "original": "paneer",
                                "replacement": "unknown",
                            },
                        ],
                        "constraints": [],
                        "requires_clarification": True,
                        "clarification_question": "What would you like to use instead?",
                    }
                }
            )
        )
        agent_turn(self.s, "Make it for four and replace the paneer", tools=tools)
        tools._chat.assert_called_once()
        self.assertEqual(self.s["decision"].intent, "clarify")
        self.assertEqual(self.s["decision"].operations, [first])
        self.assertEqual(self.s["recipe_version"], 0)

    def test_dietary_scope_is_preserved(self):
        begin_recipe_review(self.s, self.recipe)
        request = "One diner avoids all dairy products"
        self.tools.interpret.return_value = self.edit_reply(
            AdaptDiet(operation="adapt_diet", requirement="omit paneer"),
            constraints=["omit paneer"],
        )
        self.assertIn("unchanged", self.turn(request))
        self.assertEqual(self.s["decision"].constraints, [request])
        self.assertEqual(self.s["decision"].operations[0].requirement, request)
        self.assertEqual(self.s["recipe_version"], 0)

    def test_indirect_approval_recommendation_and_end(self):
        self.turn("Suggest a recipe")
        other = self.recipe.model_copy(deep=True)
        other.recipe.name = "Another suggestion"
        self.tools.recommend.return_value = ("second", other)
        self.tools.interpret.return_value = _simple_reply("recommend_another")
        self.turn("Not in the mood for this dish")
        self.assertEqual(self.s["decision"].intent, "recommend_another")
        self.assertEqual(self.s["draft_recipe"], other)
        self.tools.interpret.return_value = _simple_reply("approve_recipe")
        self.turn("This looks good. Let's start")
        self.assertEqual(self.s["status"], "approved")
        self.s = initialise_agent_state()
        begin_recipe_review(self.s, self.recipe)
        self.tools.interpret.return_value = _simple_reply("end_session")
        self.turn("I will cook later")
        self.assertEqual(self.s["status"], "ended")
        self.assertIsNone(self.s["cooking_session"])

    def test_recommendation_failure_keeps_the_existing_review(self):
        self.turn("Suggest dinner")
        self.tools.recommend.side_effect = ValueError("No further matches")
        self.assertIn("No further matches", self.turn("different recipe"))
        self.assertEqual(self.s["seen_recipe_ids"], ["first"])
        self.assertEqual(self.s["draft_recipe"], self.recipe)
        self.assertEqual(self.s["status"], "reviewing")

    def test_cancel_and_no_implicit_approval(self):
        begin_recipe_review(self.s, self.recipe)
        self.tools.interpret.return_value = self.edit_reply(question="Which item?")
        self.turn("Remove it")
        self.turn("cancel")
        self.assertEqual(self.s["status"], "reviewing")
        self.assertIsNone(self.s["pending_request"])
        self.tools.interpret.return_value = _simple_reply("approve_recipe")
        self.turn("Maybe later")
        self.assertIsNone(self.s["cooking_session"])
        self.assertIsNone(self.s["approved_recipe"])


class ClarificationTests(unittest.TestCase):
    def setUp(self):
        self.s = initialise_agent_state()
        self.recipe, _ = _version_example()
        self.item = self.recipe.ingredients[1].name
        self.tools = AgentTools()
        self.tools._chat = Mock()
        self.scale = {"operation": "scale_servings", "target_servings": 4}
        self.reduce = {"operation": "adjust_quantity", "ingredient": self.item, "factor": "1/2"}
        self.question = f"Would you like less {self.item}, and if so, how much less?"

    def reply(self, edits, question=None, constraints=None):
        self.tools._chat.return_value = json.dumps(
            {
                "decision": {
                    "intent": "clarify" if question else "modify_recipe",
                    "operations": edits,
                    "constraints": constraints or [],
                    "requires_clarification": bool(question),
                    "clarification_question": question,
                }
            }
        )

    def turn(self, message):
        count = self.tools._chat.call_count
        text = agent_turn(self.s, message, tools=self.tools)
        self.assertEqual(self.tools._chat.call_count, count + 1)
        return text

    def start(self):
        begin_recipe_review(self.s, self.recipe)
        self.reply([self.scale], self.question, ["lighter dish"])
        self.assertEqual(self.turn("Make it for four and keep it light"), self.question)
        self.assertEqual(self.s["status"], "awaiting_clarification")
        self.assertEqual(self.s["recipe_version"], 0)
        self.assertEqual(self.s["draft_recipe"], self.recipe)
        self.assertEqual(self.s["pending_request"]["identified_operations"], [self.scale])

    def test_missing_factor_never_publishes_the_other_edits(self):
        begin_recipe_review(self.s, self.recipe)
        self.reply([self.scale, {"operation": "adjust_quantity", "ingredient": self.item}])
        self.assertIn(self.item, self.turn(f"Make it for four with less {self.item}"))
        self.assertEqual(self.s["pending_request"]["identified_operations"], [self.scale])
        self.assertEqual(self.s["recipe_version"], 0)

    def test_answer_completes_the_plan_in_order(self):
        self.start()
        self.reply([self.reduce])  # Even if the model omits the already identified edit.
        message = f"Just reduce the {self.item} by half."
        response = self.turn(message)
        context = self.tools._chat.call_args.args[1]
        self.assertEqual(context["message"], message)
        self.assertEqual(context["pending_request"]["question"], self.question)
        self.assertEqual(
            context["pending_request"]["original_request"], "Make it for four and keep it light"
        )
        self.assertEqual(context["pending_request"]["constraints"], ["lighter dish"])
        self.assertEqual(context["current_draft"]["ingredients"][1]["quantity"], "1")
        self.assertEqual(self.s["modification_plan"], [self.scale, self.reduce])
        self.assertEqual(self.s["decision"].constraints, ["lighter dish"])
        self.assertEqual(
            [v.ingredients[1].quantity for v in self.s["recipe_versions"]], ["1", "2", "1"]
        )
        self.assertIn("1/2", response)
        self.assertTrue(validate_modified_recipe(self.s["draft_recipe"])["valid"])
        self.assertEqual(self.s["status"], "reviewing")
        self.assertIsNone(self.s["pending_request"])

    def test_repeat_clarification_and_preview(self):
        self.start()
        self.reply([self.scale, self.reduce])  # An invented amount must not be applied.
        self.turn(f"Less {self.item}")
        pending = self.s["pending_request"]
        self.assertIn(self.item, pending["question"])
        self.assertEqual(pending["original_request"], "Make it for four and keep it light")
        self.assertEqual(
            pending["answers"], [{"question": self.question, "answer": f"Less {self.item}"}]
        )
        self.assertEqual(self.s["recipe_version"], 0)
        self.reply([self.reduce, self.scale, self.reduce])
        decision = plan_user_request(
            {**self.s, "user_input": "Reduce it by a third"}, tools=self.tools
        )
        self.assertEqual(
            [op.operation for op in decision.operations], ["scale_servings", "adjust_quantity"]
        )
        self.assertEqual(decision.operations[-1].factor, "2/3")
        self.assertEqual(self.s["recipe_version"], 0)
        self.assertIs(self.s["pending_request"], pending)
        self.turn("Reduce it by a third")
        self.assertEqual(self.s["draft_recipe"].ingredients[1].quantity, "1 1/3")
        self.assertIsNone(self.s["pending_request"])

    def test_unknown_baseline_needs_a_final_amount(self):
        self.recipe.ingredients[1].quantity = None
        self.recipe.ingredients[1].unit = None
        self.start()
        self.reply([self.reduce])
        self.assertIn("final quantity", self.turn(f"Half the {self.item}"))
        self.assertEqual(self.s["recipe_version"], 0)
        self.assertEqual(self.s["pending_request"]["identified_operations"], [self.scale])
        self.reply(
            [
                {
                    "operation": "update_ingredient_quantity",
                    "ingredient": self.item,
                    "quantity": "3",
                    "unit": "handfuls",
                }
            ]
        )
        result = self.turn("Use three handfuls in total")
        self.assertIn("3 handfuls", result)
        self.assertNotIn(f"{self.item}: missing quantity", result)
        item = self.s["draft_recipe"].ingredients[1]
        self.assertEqual((item.quantity, item.unit), ("3", "handfuls"))
        self.assertEqual(self.s["draft_recipe"].recipe.servings, "4")
        self.assertIsNone(self.s["pending_request"])

    def test_failed_batch_keeps_pending_request_and_original(self):
        self.start()
        pending = deepcopy(self.s["pending_request"])
        self.reply([self.scale, {"operation": "remove_ingredient", "ingredient": self.item}])
        self.assertIn("pending", self.turn(f"Remove {self.item}"))
        self.assertEqual(self.s["recipe_versions"], [self.recipe])
        self.assertEqual(self.s["pending_request"], pending)
        self.reply([self.reduce])
        self.turn(f"Half the {self.item}")
        self.assertEqual(self.s["recipe_version"], 2)
        self.assertIsNone(self.s["pending_request"])

    def test_missing_original_servings_keeps_the_target(self):
        self.recipe.recipe.servings = None
        self.start()
        self.reply([self.reduce])
        self.assertIn("original quantities", self.turn(f"Half the {self.item}"))
        self.assertEqual(self.s["recipe_version"], 0)
        self.reply([{"operation": "scale_servings", "target_servings": 2}])
        self.turn("The original serves two")
        self.assertEqual(self.s["recipe_version"], 2)
        self.assertEqual(self.s["draft_recipe"].recipe.servings, "4")
        self.assertIsNone(self.s["original_recipe"].recipe.servings)
        self.assertIsNone(self.s["pending_request"])

    def test_unfamiliar_ingredient_ranges_and_units(self):
        self.recipe.ingredients[1].name = "test crop"
        self.recipe.ingredients[1].quantity = "2–5"
        self.recipe.ingredients[1].unit = "measures"
        updated = adjust_quantity(self.recipe, "test crop", "3/7")
        self.assertEqual(updated.ingredients[1].quantity, "6/7–2 1/7")
        self.assertEqual(updated.ingredients[1].unit, "measures")
        self.assertEqual(self.recipe.ingredients[1].quantity, "2–5")
        for bad in (0, -1, "1/0", "a bit", "nan"):
            with self.assertRaises(ValueError):
                adjust_quantity(self.recipe, "test crop", bad)
