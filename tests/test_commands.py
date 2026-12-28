"""Exercise offline command routes and the interactive product notebook."""

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from evaluations.experiments import replay_queries
from examples.review import run_product_demo
from src.agents.commands import route_customisation
from tests.fixtures import _sample_chilli_rice
from tests.scenarios import cooking_answer, recovery_assessment, side_question


def test_customisation_routes():
    # Exercise the ten example routes. Deferred requests never invoke external services.
    route_examples = [
        ("Make this for four people", "Serving adjustment", "applied"),
        ("Convert cups to grams", "Unit conversion", "deferred"),
        ("Remove coriander garnish", "Optional ingredient removal", "applied"),
        ("Make it less spicy", "Quantity adjustment", "deferred"),
        ("Replace paneer with tofu", "Ingredient substitution", "deferred"),
        ("Make this vegan", "Dietary adaptation", "deferred"),
        ("Prepare without a pressure cooker", "Equipment substitution", "deferred"),
        ("Finish within 20 minutes", "Time constraint", "deferred"),
        ("Reduce the number of utensils", "Process modification", "deferred"),
        ("Add more vegetables", "Recipe modification", "deferred"),
    ]

    sample = _sample_chilli_rice()
    print(f"{'Request':<35} {'Modification':<29} {'Status':<10} Method")
    for request, kind, status in route_examples:
        result = route_customisation(sample, request)
        assert (result["modification_type"], result["status"]) == (kind, status), request
        assert (result["recipe"] is None) == (status == "deferred")
        print(f"{request:<35} {kind:<29} {status:<10} {result['method']}")

    assert (
        route_customisation(sample, "Set green chillies to 1")["recipe"].ingredients[2].quantity
        == "1"
    )
    assert route_customisation(sample, "Remove rice")["status"] == "needs_clarification"
    assert route_customisation(sample, "Make it better")["recipe"] is None
    assert route_customisation(sample, "Remove coriander and make it vegan")["recipe"] is None
    assert sample == _sample_chilli_rice()
    # Additional checks with labels and targets supplied by the request or the recipe.
    assert (
        route_customisation(sample, "Make this for twenty-seven people")["recipe"].recipe.servings
        == "27"
    )
    assert route_customisation(sample, "Finish within a quarter of an hour")["status"] == "deferred"
    item = sample.ingredients[0]
    explicit_edit = {"intent": "set_quantity", "ingredient": item.name, "quantity": "⅔"}
    assert route_customisation(sample, explicit_edit)["recipe"].ingredients[0].quantity == "2/3"
    assert (
        route_customisation(sample, {**explicit_edit, "quantity": "3 incompatible-units"})["recipe"]
        is None
    )
    assert (
        route_customisation(sample, {"intent": "scale", "target_servings": 51})[
            "recipe"
        ].recipe.servings
        == "51"
    )


def test_one_cell_product_demo(monkeypatch, capsys):
    """Exercise the notebook entry point, including two active tasks, without Ollama."""
    monkeypatch.chdir(Path(__file__).resolve().parents[1] / "notebooks")
    notebook = json.loads(Path("06_product_demo.ipynb").read_text())
    (cell,) = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    answers = [
        "debug",
        "",
        "99",
        "browse",
        "2",
        "missing_ingredients",
        "99",
        "back",
        "insufficient_time",
        "tomorrow",
        "cancel",
        "missing_ingredients",
        "5",
        "approve",
        "undo",
        "redo",
        "accept_recipe",
        "-1",
        "2",
        "confirm_checklist",
        "start_cooking",
        "3",
        "abc",
        "cancel",
        "timer 60",
        "pause",
        "timers",
        "resume",
        "2",
        "done",
        "back",
        "return",
        "steps",
        *(["done"] * 5),
        "history",
        "exit",
    ]
    namespace = {}
    with (
        patch("builtins.input", side_effect=answers) as read,
        patch("ollama.Client.chat", side_effect=AssertionError),
        patch("ollama.embed", side_effect=AssertionError),
    ):
        exec("".join(cell["source"]), namespace)
    assert read.call_count == len(answers)
    output = capsys.readouterr().out
    assert "Please try again" in output and "Input cancelled." in output
    assert "start_step → cooking_tasks" in output and "return_to_active → cooking_tasks" in output
    assert "Cooking and timers paused" in output and "Cooking and timers resumed" in output
    assert 'Tool · {"tool": "remove_ingredient"' in output
    log = namespace["transcript"]
    assert ("You", "Missing · paneer or yoghurt (optional)") in log
    assert "100%" in log[-3][1] and log[-1] == ("CookMate", "Session closed.")


def test_demo_recovers_from_pre_session_kernel():
    """Simulate modules cached before the session graph was added, outside pytest's imports."""
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/06_product_demo.ipynb").read_text())
    (cell,) = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    stale_kernel = """
import src.workflows
import src.schemas.state
del src.workflows.build_session_graph
del src.schemas.state.SessionInput
"""
    run = subprocess.run(
        [sys.executable, "-B", "-c", stale_kernel + "".join(cell["source"])],
        cwd=root,
        input="browse\n2\n1\n4\n1\n1\ndone\nexit\n",
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr
    assert "1/6 complete" in run.stdout and "Session closed." in run.stdout


def test_demo_questions_preserve_edit_and_recovery(capsys):
    question, answer = side_question
    answers = [
        "Aubergine with coconut",
        "browse",
        "2",
        "2",
        "paneer or yoghurt",
        question,
        "approve",
        "1",
        "4",
        "1",
        "1",
        "My gravy has lumps. How can I fix this?",
        f"ask {question}",
        "sources",
        "approve",
        "exit",
    ]
    replies = [answer, {"intent": "problem", "explicit_request": "How can I fix this?"},
               {**recovery_assessment, "uncertainty": "low"}, cooking_answer]
    with (
        patch("builtins.input", side_effect=answers),
        replay_queries(aliases={"My gravy has lumps. How can I fix this?": "How do I prevent lumps in gravy?"}),
        patch(
            "ollama.Client.chat",
            return_value={"message": {"content": json.dumps({"semantic_query": answers[0]})}},
        ),
        patch("src.agents.review.AgentTools._chat", side_effect=[json.dumps(r) for r in replies]),
    ):
        log = run_product_demo(debug=True)
    output = capsys.readouterr().out
    assert "search_recipes → recipe_cards" in output
    assert '"intent": "ask_question"' in output
    assert "Suggested recovery for step" in output and "Approved for step" in output
    assert "Simmering / Overview" in output
    assert sum("Still awaiting approval" in message for _, message in log) == 2


def test_demo_reset_model_failure_and_missing_servings(capsys):
    answers = ["I want pasta", "browse", "3", "1", "1", "recipe", "reset", "history", "exit"]
    with (
        patch("builtins.input", side_effect=answers),
        patch("ollama.Client.chat", side_effect=ConnectionError),
    ):
        log = run_product_demo()
    output = capsys.readouterr().out
    assert "Cooking help is temporarily unavailable" in output
    assert "no serving count" in output and "viewing step 1" in output
    assert "New session started." in output and "[debug]" not in output
    assert [who for who, _ in log] == ["CookMate", "You", "CookMate"]
    assert log[1] == ("You", "exit")
