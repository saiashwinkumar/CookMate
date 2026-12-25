"""Evaluate review decisions against the expected intent and ordered operations."""

from collections.abc import Iterable
from time import perf_counter

import pandas as pd

from evaluations.cases import planner_cases
from src.agents.review import decide_recipe_intent
from src.schemas.review import AgentDecision
from src.workflows.review import execute_plan
from tests.fixtures import fresh_review


def evaluate_planner(cases: Iterable[tuple] = planner_cases) -> pd.DataFrame:
    rows = []
    for text, expected_intent, expected_ops in cases:
        s = fresh_review()
        start = perf_counter()
        row = {
            "input": text,
            "expected_intent": expected_intent,
            "expected_operations": expected_ops,
            "intent_correct": False,
            "operations_correct": False,
            "passed": False,
            "error": None,
        }
        try:
            decision = decide_recipe_intent(s, text)
            actual_ops = decision.model_dump(exclude_none=True)["operations"]
            row["actual_intent"] = decision.intent
            row["actual_operations"] = actual_ops
            row["clarification_question"] = decision.clarification_question
            row["intent_correct"] = decision.intent == expected_intent
            row["operations_correct"] = actual_ops == expected_ops
            row["passed"] = row["intent_correct"] and row["operations_correct"]
        except Exception as exc:
            row["error"] = repr(exc)
        row["latency_seconds"] = round(perf_counter() - start, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def planner_metrics(results: pd.DataFrame) -> dict:
    """Aggregate accuracy and latency across the entire dataset, including failures."""
    return {
        "total": len(results),
        "intent_accuracy": results["intent_correct"].mean(),
        "operation_accuracy": results["operations_correct"].mean(),
        "exact_plan_accuracy": results["passed"].mean(),
        "average_latency": round(results["latency_seconds"].mean(), 2),
        "p95_latency": round(results["latency_seconds"].quantile(0.95), 2),
        "execution_errors": results["error"].notna().sum(),
    }


def failed_cases(results: pd.DataFrame) -> pd.DataFrame:
    return results[~results["passed"]]


def tool_selection(results: pd.DataFrame) -> pd.DataFrame:
    """Check ordered dispatch on isolated drafts. A pending plan authorizes no tools."""
    rows = []
    for row in results.to_dict("records"):
        expected = (
            [op["operation"] for op in row["expected_operations"]]
            if row["expected_intent"] == "modify_recipe"
            else []
        )
        actual = []
        error = row["error"]
        if error is None and row["actual_intent"] == "modify_recipe":
            try:
                decision = AgentDecision(
                    intent="modify_recipe",
                    operations=row["actual_operations"],
                    requires_clarification=False,
                )
                update = execute_plan(fresh_review(), decision)
                actual = [item["tool"] for item in update["tool_results"]]
            except (ValueError, TypeError, RuntimeError) as exc:
                error = str(exc)
        rows.append(
            {
                "input": row["input"],
                "expected_tools": expected,
                "executed_tools": actual,
                "tool_match": error is None and actual == expected,
                "error": error,
            }
        )
    return pd.DataFrame(rows)


def intent_performance(planner_results: pd.DataFrame) -> pd.DataFrame:
    return (
        planner_results.groupby("expected_intent")
        .agg(
            test_cases=("input", "count"),
            intent_accuracy=("intent_correct", "mean"),
            plan_accuracy=("passed", "mean"),
            avg_latency=("latency_seconds", "mean"),
        )
        .round(3)
    )


def holdout_recipe(key: str):
    from cookmate_schema import StructuredRecipe
    from evaluations.cases import adaptation_holdouts

    title, ingredients, steps = adaptation_holdouts[key]
    return StructuredRecipe.model_validate(
        {
            "recipe": dict(
                name=title,
                cuisine=None,
                description=None,
                servings="2",
                difficulty=None,
                remarks=[],
            ),
            "ingredients": [
                dict(
                    ingredient_id=i,
                    name=name,
                    quantity=None,
                    unit=None,
                    preparation_state=None,
                    optionality=None,
                )
                for i, name in enumerate(ingredients, 1)
            ],
            "equipment": [],
            "cooking_conditions": [],
            "instructions": [
                dict(
                    step_id=i,
                    action=action,
                    ingredient_ids=ids,
                    duration=None,
                    dependencies=[i - 1] if i > 1 else [],
                )
                for i, (action, ids) in enumerate(steps, 1)
            ],
            "metadata": dict(
                source="Synthetic evaluation", extraction_version="adaptation-v1", revision_id=None
            ),
        }
    )


def evaluate_adaptations(cases=None) -> pd.DataFrame:
    """Opt-in local evaluation. Include actual proposal acceptance and preservation checks."""
    from evaluations.cases import adaptation_cases, adaptation_holdouts
    from src.config import settings
    from src.workflows import build_session_graph, initialise_session, invoke_event
    from src.workflows.customization import draft
    from tests.catalog import catalog_snapshot

    rows = []
    with catalog_snapshot() as catalog:
        graph = build_session_graph(catalog)
        for name, rid, message, expected in adaptation_cases if cases is None else cases:
            start = perf_counter()
            row = {
                "case": name,
                "model": settings.LLM_MODEL,
                "embedding": settings.EMBEDDING_MODEL,
                "dataset": "adaptation-v1",
                "passed": False,
            }
            try:
                thread = initialise_session(graph)
                if rid in adaptation_holdouts:
                    catalog.recipes[rid] = holdout_recipe(rid)

                def turn(event, **kw):
                    return invoke_event(graph, thread, event, **kw)

                turn("select_recipe", recipe_id=rid)
                if name == "mid-cook":
                    turn("accept_recipe")
                    turn("set_servings", servings=2)
                    turn("confirm_checklist", recipe_id=rid, version=0)
                    turn("start_cooking", recipe_id=rid, version=0)
                    turn("complete_step", step_id=1)
                before = graph.get_state(thread).values
                if isinstance(message, list):
                    turn("missing_ingredients")
                    response = turn("submit_ingredients", ingredient_ids=message)
                else:
                    response = turn("user_message", message=message)
                state = graph.get_state(thread).values
                decision = state["decision"] or {}
                row.update(
                    response=response["type"],
                    action=decision.get("recommended_action"),
                    message=response["message"],
                    decision=decision,
                )
                ok = (
                    response["type"] in expected
                    and state["recipe_history"] == before["recipe_history"]
                )
                if response["type"] == "clarification":
                    question = response["data"].get("pending_question", "")
                    ok &= "?" in question and "couldn't validate" not in question
                    if name == "ambiguous":
                        ok &= (
                            decision.get("intent") == "clarify"
                            or decision.get("recommended_action") == "request_clarification"
                        )
                if name == "identity":
                    ok &= any(
                        word in response["message"].casefold()
                        for word in ("eggplant", "brinjal", "aubergine")
                    )
                if response["type"] == "modification_proposal":
                    pid = response["data"]["proposal_id"]
                    accepted = turn("accept_proposal", proposal_id=pid)
                    changed = graph.get_state(thread).values
                    ok &= accepted["type"] in {"recipe_preview", "cooking_tasks"} and draft(
                        changed
                    ) != draft(before)
                    required = {
                        "optional": [5],
                        "aromatic": [2],
                        "combined": [2, 4],
                        "unseen omission": [3],
                        "mid-cook": [3],
                    }.get(name, [])
                    ok &= not set(required).intersection(
                        i.ingredient_id for i in draft(changed).ingredients
                    )
                    if name == "mid-cook":
                        ok &= changed["cooking_session"]["completed_steps"] == [1]
                row["passed"] = ok
            except Exception as exc:
                row["message"] = str(exc)
            finally:
                if rid in adaptation_holdouts:
                    catalog.recipes.pop(rid, None)
            row["seconds"] = round(perf_counter() - start, 2)
            rows.append(row)
    return pd.DataFrame(rows)
