"""Offline plan validation, ordering and recovery."""

import json
from unittest.mock import patch

import ollama
from pydantic import ValidationError

from src.agents.planner import parse_modification_request
from src.schemas.modifications import ModificationPlan, UpdateQuantity


def test_modification_plans():
    def reply(payload):
        return {"message": {"content": json.dumps(payload)}}

    edits = [
        {"operation": "substitute_ingredient", "original": "spelt", "replacement": "millet"},
        {"operation": "scale_servings", "target_servings": 17},
        {"operation": "remove_ingredient", "ingredient": "tarragon"},
    ]
    complete = {"modifications": edits, "requires_clarification": False}
    with patch.object(ollama.Client, "chat", return_value=reply(complete)) as chat:
        parsed = parse_modification_request(
            "Swap spelt for millet, serve seventeen and omit tarragon."
        )
        assert parsed.model_dump(exclude_none=True) == complete
        assert chat.call_count == 1
        assert chat.call_args.kwargs["format"] == ModificationPlan.model_json_schema()

    partial = {
        "modifications": [edits[1]],
        "requires_clarification": True,
        "clarification_question": "What should replace the spelt?",
    }
    incomplete = {
        **complete,
        "modifications": [{"operation": "substitute_ingredient", "original": "spelt"}],
    }
    with patch.object(ollama.Client, "chat", side_effect=[reply(incomplete), reply(partial)]) as chat:
        parsed = parse_modification_request("Serve seventeen and replace the spelt.")
        assert chat.call_count == 2 and parsed.model_dump(exclude_none=True) == partial

    # Recovery may find a clear clause, but the unresolved question must stay open.
    missing_edits = {**partial, "modifications": []}
    recovered = {"modifications": [edits[1]], "requires_clarification": False}
    with patch.object(ollama.Client, "chat", side_effect=[reply(missing_edits), reply(recovered)]):
        parsed = parse_modification_request("Serve seventeen and replace the spelt.")
        assert parsed.model_dump(exclude_none=True) == partial

    for invalid in [
        {**complete, "modifications": []},
        {**complete, "modifications": [{**edits[1], "target_servings": 0}]},
        {**complete, "modifications": [{**edits[0], "replacement": "unknown"}]},
        {**complete, "modifications": [{**edits[2], "extra": "unrequested"}]},
        {**complete, "modifications": [{"operation": "generate_recipe"}]},
        {**complete, "recipe": {}},
        {**complete, "requires_clarification": True},
    ]:
        try:
            ModificationPlan.model_validate(invalid)
        except ValidationError:
            continue
        raise AssertionError(f"Unexpectedly accepted {invalid}")

    with patch.object(ollama.Client, "chat", return_value=reply(incomplete)) as chat:
        try:
            parse_modification_request("Replace the spelt.")
        except ValueError as exc:
            assert isinstance(exc.__cause__, ValidationError) and chat.call_count == 2
        else:
            raise AssertionError("Invalid operations should fail after one retry.")

    measured = UpdateQuantity(
        operation="update_ingredient_quantity",
        ingredient="sorrel",
        quantity="⅔ bunch",
        unit="bunch",
    )
    assert (measured.quantity, measured.unit) == ("⅔", "bunch")
    print("Modification plan checks passed.")
