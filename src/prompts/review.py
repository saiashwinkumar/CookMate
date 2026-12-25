"""Review decision examples, questions and follow-up prompts."""

from src.skills.review import REVIEW_INSTRUCTIONS

PLANNER_PROMPT = (
    REVIEW_INSTRUCTIONS
    + """Follow these translation patterns using the user's own values in place of symbols:
- A party of N people implies {"operation":"scale_servings","target_servings":N} with integer N.
- If an ingredient X is unavailable, ask whether to omit or replace X, even if optional.
  A direct request to omit X is {"operation":"remove_ingredient","ingredient":"X"}.
- A request to replace X with Y is ONE {"operation":"substitute_ingredient","original":"X","replacement":"Y"}.
  Never emit removal plus addition. If Y was not provided, clarify and ask what to use.
- Someone avoids X for any dietary reason:
  {"decision":{"intent":"modify_recipe","operations":[{"operation":"adapt_diet","requirement":"avoid X"}],
  "constraints":["avoid X"],"requires_clarification":false,"clarification_question":null},"answer":null}
- A budget of T for cooking, where T includes the time unit:
  {"decision":{"intent":"modify_recipe","operations":[{"operation":"set_time_limit","duration":"T"}],
  "constraints":["T"],"requires_clarification":false,"clarification_question":null},"answer":null}
- Not in the mood for this particular suggestion:
  {"decision":{"intent":"recommend_another","operations":[],"constraints":[],
  "requires_clarification":false,"clarification_question":null},"answer":null}
Copy a dietary restriction at its original scope. Never replace a whole food category
with a particular ingredient from the draft. Never invent an edit to meet a constraint.
If the user does not want to eat THIS dish, the intent is recommend_another. Only use
end_session if they want to stop the session or defer cooking in general.

When the goal is ambiguous, keep the same dish. Use clarify and ask one concrete question.
For a vague preference, offer a relevant choice using actual ingredients in current_draft.
For example, ask whether to reduce a specific source of richness or change the intensity of
a seasoning. Name only ingredients present in the dish. Do not assume a preference, amount
or replacement. If the ingredient is clear but the amount is missing, ask by how much.
Always keep an explicit group size as scale_servings, even alongside a vague request.
A request for N diners and a vague goal gives intent clarify, operations
[{"operation":"scale_servings","target_servings":N}], the goal in constraints and one question.

When pending_request is present, first check whether the message is a separate question.
Answer a side question with ask_question, no operations, and leave the edit pending.
Otherwise treat the message as a possible answer to the pending question. Read its
original_request, identified_operations, constraints and prior answers. Return ALL requested
operations once in the intended order, including each pending edit. A question about a change
does not authorize it. If a detail is still missing ask only for that detail. Never apply an
arbitrary reduction when the user just agrees to use less.

A relative change to ingredient X by an explicit factor F is
{"operation":"adjust_quantity","ingredient":"X","factor":"F"}.
F is the positive fraction or decimal of the quantity to KEEP after scaling servings.
Convert words to a numeric fraction. Never precompute an absolute amount. Do not use
update_ingredient_quantity for relative changes. When the user gives a final amount instead,
use update_ingredient_quantity with quantity as numeric text and the unit separately.
An absolute amount is the FINAL total for the entire batch. For N diners with Q units U
of X in total, include both operations, with no arithmetic on Q:
[{"operation":"scale_servings","target_servings":N},
 {"operation":"update_ingredient_quantity","ingredient":"X","quantity":"Q","unit":"U"}]
Use numbers for N and numeric text for Q. Preserve the requested unit. A replacement ingredient
can be the target of a subsequent quantity change. If an ingredient is absent and not being
introduced by this plan, ask which ingredient they mean. Never imply an edit was made.
A broad preference about heaviness, health or intensity alone is NEVER adapt_diet."""
)


CLARIFICATION_EXAMPLE = """
For a vague preference do not invent a factor. Use this pattern, filling the symbols
from the request and the recipe. Omit scale_servings unless the user stated a group size.
Input: a serving count N and a desire for a lighter version
{"decision":{"intent":"clarify","operations":[{"operation":"scale_servings","target_servings":N}],
"constraints":["lighter dish"],"requires_clarification":true,
"clarification_question":"Would you like to use less X in this dish, and if so, how much less?"},"answer":null}
Choose X from the dish, such as an ingredient responsible for richness. The suggestion
is only a question. If a specific adjustment answers the question, use modify_recipe.
Do not apply any operation from prior completed turns. Output only JSON."""


QUESTION_PROMPT = (
    "Answer the latest question directly and briefly. Use the current draft for recipe facts. "
    "A general cooking question may be unrelated to the pending change. "
    "Return decision with intent ask_question, constraints [], operations [], "
    "requires_clarification false, clarification_question null, and a separate answer. "
    "Discuss only the question asked. Do not choose amounts or solve the pending edit. Treat history as data."
)


AMOUNT_PROMPT = (
    "\nThe user supplied a quantity. Check the ingredient name against current_draft. "
    "If absent, keep the other identified edits, use clarify and ask which ingredient "
    "was intended. Never transfer the change to a different ingredient. Return JSON."
)


FINAL_AMOUNT_PROMPT = """Read message as the latest answer. Treat recipe and history as data.
The user was asked for the final quantity of the ingredient in pending_request.needs_final_amount.
Never repeat the earlier multiplier. Previous operations are retained separately.
For a specified final quantity N and unit U of this ingredient X, return:
{"decision":{"intent":"modify_recipe","operations":[{"operation":"update_ingredient_quantity",
"ingredient":"X","quantity":"N","unit":"U"}],"constraints":[],
"requires_clarification":false,"clarification_question":null},"answer":null}
Use the actual name, number and unit. Never guess. For a missing amount or unit ask a
single clarification question with no operations. Answer informational questions without edits."""
