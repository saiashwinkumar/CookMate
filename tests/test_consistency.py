"""Complete recipe checks preserve inherited uncertainty and catch introduced defects."""

import pytest

from evaluations.planner import holdout_recipe
from src.tools.consistency import inspect_consistency, validate_consistency
from src.tools.ingredients import _ingredient
from src.tools.validation import AdaptationIssue


@pytest.mark.parametrize(
    ("defect", "code"),
    [
        ("duplicate", "duplicate_step"),
        ("link", "missing_ingredient_link"),
        ("dependency", "missing_step_dependency"),
        ("batter", "missing_intermediate_dependency"),
        ("quantity", "step_amount_exceeds_batch"),
        ("duration", "conflicting_duration"),
        ("negative_time", "invalid_duration"),
        ("equipment", "duplicate_equipment"),
        ("unrealistic", "impractical_batch_amount"),
    ],
)
def test_new_defects_are_blocked(defect, code):
    before = holdout_recipe("pear")
    candidate = before.model_copy(deep=True)
    last = candidate.instructions[-1]
    if defect == "duplicate":
        last.action = candidate.instructions[-2].action
        last.ingredient_ids = list(candidate.instructions[-2].ingredient_ids)
    elif defect == "link":
        last.action = "Serve with chives."
    elif defect == "dependency":
        last.action = "Serve the mixture from step 9."
    elif defect == "batter":
        candidate.instructions[0].action = "Mix the pears into a batter."
        last.dependencies = []
        last.action = "Dip the radishes in the batter."
        last.ingredient_ids = [_ingredient(candidate, "radishes").ingredient_id]
    elif defect == "quantity":
        oil = _ingredient(candidate, "olive oil")
        oil.quantity, oil.unit = "50", "g"
        candidate.instructions[2].action = "Dress with 40 g olive oil."
        last.action = "Serve with 20 g olive oil."
        last.ingredient_ids = [oil.ingredient_id]
    elif defect == "duration":
        last.action, last.duration = "Allow the salad to rest for 10 minutes.", "2 minutes"
    elif defect == "negative_time":
        last.action = "Let it rest for -2 minutes."
    elif defect == "equipment":
        from cookmate_schema import RecipeEquipment

        candidate.equipment.extend(
            [
                RecipeEquipment(name="Bowl", necessity="required"),
                RecipeEquipment(name="bowl", necessity="optional"),
            ]
        )
    else:
        oil = _ingredient(candidate, "olive oil")
        oil.quantity, oil.unit = "500", "L"
    assert code in {finding.code for finding in inspect_consistency(candidate)}
    with pytest.raises(AdaptationIssue):
        validate_consistency(before, candidate)


def test_unchanged_source_gap_is_visible_without_blocking_an_unrelated_edit():
    before = holdout_recipe("pear")
    before.instructions[0].ingredient_ids = []
    candidate = before.model_copy(deep=True)
    candidate.instructions[-1].action = "Serve chilled."
    assert any(f.code == "missing_ingredient_link" for f in inspect_consistency(candidate))
    assert validate_consistency(before, candidate) == []


def test_ambiguous_preparation_sequence_is_sent_to_a_focused_audit():
    import json
    from unittest.mock import patch

    from src.agents.planner import review_consistency
    from src.agents.review import AgentTools

    before = holdout_recipe("pear")
    before.instructions[0].action = "Slice the pears."
    before.instructions[0].ingredient_ids = [1]
    before.instructions[2].action = "Dress the pears, endive and radishes with olive oil."
    before.instructions[2].ingredient_ids = [1, 2, 4, 5]
    candidate = before.model_copy(deep=True)
    candidate.instructions[1].action = "Dice the pears."
    candidate.instructions[1].ingredient_ids = [1]
    concerns = validate_consistency(before, candidate)
    assert [item.code for item in concerns] == ["prep_sequence"]
    verdict = {
        "resolutions": [{"issue_id": 1, "conflict": False, "reason": "Slicing can precede dicing."}]
    }
    with patch.object(AgentTools, "_chat", return_value=json.dumps(verdict)) as model:
        assert review_consistency(candidate, concerns) == 1
    assert [step["step_id"] for step in model.call_args.args[1]["steps"]] == [1, 2]
