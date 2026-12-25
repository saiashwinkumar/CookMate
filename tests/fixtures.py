"""Independent recipes and edit plans for offline checks and evaluation."""

from cookmate_schema import (
    RecipeCookingCondition,
    RecipeDetails,
    RecipeEquipment,
    RecipeIngredient,
    RecipeInstruction,
    RecipeMetadata,
    StructuredRecipe,
)
from src.schemas.events import REVIEW
from src.schemas.modifications import ModificationPlan, ScaleServings, UpdateQuantity
from src.schemas.review import AgentDecision, initialise_agent_state
from src.schemas.state import initialise_cookmate_state
from src.workflows.review import begin_recipe_review, execute_plan
from src.workflows.state import load_review, review_update


def _sample_chilli_rice() -> StructuredRecipe:
    return StructuredRecipe(
        recipe=RecipeDetails(
            name="Chilli rice",
            cuisine=None,
            description=None,
            servings="2",
            difficulty=None,
            remarks=[],
        ),
        ingredients=[
            RecipeIngredient(
                name=name, quantity=amount, unit=unit, preparation_state=None, optionality=optional
            )
            for name, amount, unit, optional in [
                ("Rice", "1½", "cups", False),
                ("Oil", "0.5", "tbsp", False),
                ("Green chillies", "1–2", None, False),
                ("Salt", "to taste", None, None),
                ("Coriander", "¼ teaspoon", None, True),
            ]
        ],
        equipment=[
            RecipeEquipment(name="Pan", necessity="required"),
            RecipeEquipment(name="Bowl", necessity="optional"),
            RecipeEquipment(name="Spoon", necessity="unspecified"),
        ],
        instructions=[
            RecipeInstruction(step_id=n, action=text, duration=duration, dependencies=deps)
            for n, text, duration, deps in [
                (10, "Boil until tender.", "15 minutes", []),
                (20, "Heat oil and fry the chillies.", "1 minute", []),
                (30, "Fold together and season with salt.", None, [10, 20]),
                (40, "Garnish with coriander.", None, [30]),
                (50, "Serve warm.", None, [40]),
            ]
        ],
        cooking_conditions=[
            RecipeCookingCondition(
                step_id=n, temperature=None, flame_intensity=heat, completion_indicator=cue
            )
            for n, heat, cue in [
                (10, "low", "Rice is tender"),
                (20, "medium", "Fragrant"),
                (30, "low", "Heated through"),
                (40, None, "Evenly scattered"),
            ]
        ],
        metadata=RecipeMetadata(
            source="Test fixture", revision_id=None, extraction_version="1.1.0"
        ),
    )


def _version_example():

    recipe = StructuredRecipe(
        recipe=RecipeDetails(
            name="Paneer and greens",
            cuisine=None,
            description=None,
            servings="2",
            difficulty=None,
            remarks=[],
        ),
        ingredients=[
            RecipeIngredient(
                ingredient_id=i,
                name=name,
                quantity=quantity,
                unit=unit,
                preparation_state=None,
                optionality=optional,
            )
            for i, name, quantity, unit, optional in [
                (1, "paneer", "150", "g", False),
                (2, "greens", "1", "bunch", False),
                (3, "onions", "½", None, True),
            ]
        ],
        equipment=[RecipeEquipment(name="Pan", necessity="required")],
        instructions=[
            RecipeInstruction(
                step_id=sid, action=action, ingredient_ids=refs, dependencies=parents, duration=None
            )
            for sid, action, refs, parents in [
                (10, "Brown the paneer in a pan.", [1], []),
                (20, "Wash and chop the greens.", [2], []),
                (30, "Combine and cook until wilted.", [1, 2], [10, 20]),
                (40, "Garnish with onions.", [3], [30]),
                (50, "Serve warm.", [], [40]),
            ]
        ],
        cooking_conditions=[
            RecipeCookingCondition(
                step_id=30,
                temperature=None,
                flame_intensity="medium",
                completion_indicator="Greens are wilted",
            )
        ],
        metadata=RecipeMetadata(
            source="Offline example", revision_id=None, extraction_version="1.1.0"
        ),
    )
    edits = ModificationPlan.model_validate(
        {
            "modifications": [
                {"operation": "scale_servings", "target_servings": 4},
                {"operation": "remove_ingredient", "ingredient": "onion"},
                {"operation": "substitute_ingredient", "original": "paneer", "replacement": "tofu"},
            ],
            "requires_clarification": False,
        }
    )
    return recipe, edits


def fresh_review():
    recipe, _ = _version_example()

    s = initialise_agent_state()

    begin_recipe_review(s, recipe)

    return s


def amounts(recipe):
    return {item.name: (item.quantity, item.unit) for item in recipe.ingredients}


# Reusable expected operations

scale4 = {"operation": "scale_servings", "target_servings": 4}

half = {"operation": "adjust_quantity", "ingredient": "paneer", "factor": "1/2"}

total = {
    "operation": "update_ingredient_quantity",
    "ingredient": "paneer",
    "quantity": "75",
    "unit": "g",
}

omit = {"operation": "remove_ingredient", "ingredient": "onions"}

swap = {"operation": "substitute_ingredient", "original": "paneer", "replacement": "tofu"}


def compound_review():
    recipe, _ = _version_example()
    demo = initialise_agent_state()
    begin_recipe_review(demo, recipe)
    item = recipe.ingredients[0]

    # Simulated planner output for "Use 75 g of paneer in total and make it for four."
    decision = AgentDecision(
        intent="modify_recipe",
        requires_clarification=False,
        operations=[
            UpdateQuantity(
                operation="update_ingredient_quantity",
                ingredient=item.name,
                quantity="75",
                unit=item.unit,
            ),
            ScaleServings(operation="scale_servings", target_servings=4),
        ],
    )
    demo.update(execute_plan(demo, decision))
    return demo


def review_state():
    s = initialise_cookmate_state()
    review = load_review(s)
    recipe, _ = _version_example()
    begin_recipe_review(review, recipe, recipe_id="demo")
    s.update(review_update(review), phase=REVIEW)
    return s
