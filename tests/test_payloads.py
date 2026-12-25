"""Offline checks for event registration and malformed payloads."""

import unittest

from pydantic import ValidationError

from src.schemas.events import OPEN, PHASES, RULES, UserEvent


def test_registered_phases():
    assert all(
        allowed <= OPEN and (destination is None or destination in PHASES)
        for _, allowed, destination in RULES.values()
    )


def test_invalid_payloads():
    invalid_events = [
        {"event": "set_servings", "payload": {"servings": -2}},
        {"event": "set_servings", "payload": {"servings": "four"}},
        {"event": "submit_ingredients", "payload": {"ingredient_ids": [1, 1, 3]}},
        {"event": "user_message", "payload": {"message": "   "}},
        {"event": "submit_feedback", "payload": {"rating": 8}},
        {"event": "unknown_event", "payload": {}},
        {"event": "accept_recipe", "payload": {"unexpected_field": True}},
    ]
    for raw in invalid_events:
        with unittest.TestCase().assertRaises(ValidationError):
            UserEvent.model_validate(raw)
