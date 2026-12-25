"""Offline recipe tool checks with generated names and units."""

import unittest
from fractions import Fraction
from random import Random
from string import ascii_lowercase

from cookmate_schema import RecipeIngredient
from src.tools.amounts import _parse_amount
from src.tools.edits import (
    compare_recipes,
    remove_optional_ingredient,
    scale_servings,
    update_ingredient_quantity,
)
from src.tools.ingredients import get_affected_steps, get_required_equipment
from src.tools.validation import validate_modified_recipe
from tests.fixtures import _sample_chilli_rice


class RecipeToolTests(unittest.TestCase):
    def setUp(self):
        self.base = _sample_chilli_rice()

    def test_scale_servings(self):
        scaled = scale_servings(self.base, 4)
        self.assertEqual(scaled.recipe.servings, "4")
        self.assertEqual(
            [i.quantity for i in scaled.ingredients], ["3", "1", "2–4", "to taste", "1/2 teaspoon"]
        )
        self.assertEqual(scaled.instructions, self.base.instructions)
        self.assertEqual(scaled.cooking_conditions, self.base.cooking_conditions)
        self.assertEqual(scaled.metadata, self.base.metadata)
        self.assertEqual(
            _parse_amount(scale_servings(scaled, 2).ingredients[0].quantity)[0], [Fraction(3, 2)]
        )
        self.assertEqual(self.base, _sample_chilli_rice())

    def test_serving_limits(self):
        for target in (0, -1, True, 2.5, "4-6"):
            with self.assertRaises(ValueError):
                scale_servings(self.base, target)
        for count in (None, "4–6"):
            self.base.recipe.servings = count
            with self.assertRaises(ValueError):
                scale_servings(self.base, 4)

    def test_update_quantity(self):
        updated = update_ingredient_quantity(self.base, "  RICE  ", "2 1/3")
        self.assertEqual(
            (updated.ingredients[0].quantity, updated.ingredients[0].unit), ("2 1/3", "cups")
        )
        self.assertEqual(
            update_ingredient_quantity(self.base, "coriander", 1).ingredients[4].quantity,
            "1 teaspoon",
        )
        for bad in (0, -1, "1/0", "3-1", "", "lots", True):
            with self.assertRaises(ValueError):
                update_ingredient_quantity(self.base, "Rice", bad)
        self.assertEqual(self.base, _sample_chilli_rice())

    def test_ingredient_identity(self):
        with self.assertRaisesRegex(ValueError, "Unknown"):
            update_ingredient_quantity(self.base, "ice", 1)
        self.base.ingredients.append(
            RecipeIngredient(
                name="Red chilli", quantity="1", unit=None, preparation_state=None, optionality=True
            )
        )
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            remove_optional_ingredient(self.base, "chilli")

    def test_optional_removal(self):
        changed = remove_optional_ingredient(self.base, "coriander")
        self.assertNotIn("Coriander", [i.name for i in changed.ingredients])
        self.assertEqual([s.step_id for s in changed.instructions], [10, 20, 30, 50])
        self.assertEqual(changed.instructions[-1].dependencies, [30])
        self.assertEqual([c.step_id for c in changed.cooking_conditions], [10, 20, 30])
        for name in ("Rice", "Salt"):
            with self.assertRaises(ValueError):
                remove_optional_ingredient(self.base, name)
        self.assertEqual(self.base, _sample_chilli_rice())

    def test_shared_action(self):
        self.base.instructions[3].action = "Add coriander and stir the rice."
        changed = remove_optional_ingredient(self.base, "coriander")
        self.assertEqual(changed.instructions, self.base.instructions)
        self.assertTrue(any("step 40" in w for w in validate_modified_recipe(changed)["warnings"]))

    def test_equipment(self):
        self.assertEqual(get_required_equipment(self.base), ["Pan"])

    def test_graph_impact(self):
        impact = get_affected_steps(self.base, "Oil")
        self.assertEqual(impact["direct_step_ids"], [20])  # “Boil” is unrelated.
        self.assertEqual(impact["downstream_step_ids"], [30, 40, 50])
        self.assertEqual([c["step_id"] for c in impact["cooking_conditions"]], [20, 30, 40])
        self.assertEqual(get_affected_steps(self.base, "rice")["direct_step_ids"], [10])
        self.assertEqual(get_affected_steps(self.base, "green chilli")["direct_step_ids"], [20])

    def test_short_names_and_parallel_branches(self):
        self.base.ingredients[0].name = "Dutch aubergines"
        self.base.ingredients[1].name = "Spanish onion"
        self.base.instructions[0].action = "Steam the aubergine."
        self.base.instructions[1].action = "Fry the onion."
        self.assertEqual(get_affected_steps(self.base, "aubergine")["direct_step_ids"], [10])
        self.assertEqual(get_affected_steps(self.base, "Spanish onion")["direct_step_ids"], [20])
        self.base.ingredients[2].name = "Red onion"
        self.assertEqual(get_affected_steps(self.base, "Spanish onion")["direct_step_ids"], [])

    def test_specific_ingredient_names(self):
        self.base.ingredients[0].name = "Tomatoes"
        self.base.ingredients[1].name = "Tomato paste"
        self.base.instructions[0].action = "Heat the tomato paste."
        self.base.instructions[1].action = "Chop the tomatoes."
        self.assertEqual(get_affected_steps(self.base, "tomato")["direct_step_ids"], [20])
        self.assertEqual(get_affected_steps(self.base, "tomato paste")["direct_step_ids"], [10])

    def test_validation_after_in_place_edits(self):
        self.assertTrue(validate_modified_recipe(self.base)["valid"])
        for bad_dep in (999, 50):
            self.base.instructions[0].dependencies = [bad_dep]
            self.assertFalse(validate_modified_recipe(self.base)["valid"])
        self.base.instructions[0].dependencies = []
        self.base.cooking_conditions[0].step_id = 999
        self.assertFalse(validate_modified_recipe(self.base)["valid"])
        self.base.cooking_conditions[0].step_id = 10
        self.base.ingredients[0].quantity = "-1"
        self.assertFalse(validate_modified_recipe(self.base)["valid"])

    def test_unseen_vocabulary_and_counts(self):
        # Generate names and measures independently of the code being tested.
        rng = Random(5841)
        for _ in range(50):
            name, unit, alias = ("".join(rng.choices(ascii_lowercase, k=11)) for _ in range(3))
            count, target = rng.sample(range(13, 2000), 2)
            with self.subTest(name=name, unit=unit, target=target):
                base = _sample_chilli_rice()
                base.recipe.servings = str(count)
                item = base.ingredients[-1]
                item.name, item.aliases = name, [alias]
                item.quantity, item.unit = str(count), unit
                base.instructions[3].action = f"Add {alias}."
                self.assertEqual(get_affected_steps(base, name)["affected_step_ids"], [40, 50])
                scaled = scale_servings(base, target)
                self.assertEqual(
                    (scaled.ingredients[-1].quantity, scaled.ingredients[-1].unit),
                    (str(target), unit),
                )
                edited = update_ingredient_quantity(base, alias, f"{target} {unit}")
                self.assertEqual(edited.ingredients[-1].quantity, str(target))
                self.assertEqual(
                    remove_optional_ingredient(base, alias).instructions[-1].dependencies, [30]
                )
                self.assertEqual(item.quantity, str(count))

    def test_unlisted_units_and_compounds(self):
        for unit in ("κουταλιές", "कटोरी", "scoops of arbitrary size", "qx7", "撮"):
            self.base.ingredients[0].quantity = f"½–1½ {unit}"
            self.base.ingredients[0].unit = None
            self.assertEqual(scale_servings(self.base, 4).ingredients[0].quantity, f"1–3 {unit}")
        for text in ("2 × 250 units", "2 bundles plus 3", "three and a half"):
            self.base.ingredients[0].quantity = text
            scaled = scale_servings(self.base, 4)
            self.assertEqual(scaled.ingredients[0].quantity, text)
            self.assertTrue(validate_modified_recipe(scaled)["warnings"])
        self.base.ingredients[0].quantity = "according to preference"
        self.assertEqual(
            scale_servings(self.base, 4).ingredients[0].quantity, "according to preference"
        )

    def test_explicit_references_and_pronouns(self):
        item = self.base.ingredients[-1]
        item.ingredient_id, item.name = 93, "मसाला"
        self.base.instructions[3].action = "Fold it in and stir."
        self.base.instructions[3].ingredient_ids = [93]
        self.base.instructions[0].action = f"Set aside the bowl labelled {item.name}."
        self.base.instructions[0].ingredient_ids = []
        impact = get_affected_steps(self.base, 93)
        self.assertEqual(impact["direct_step_ids"], [40])
        self.assertEqual(impact["downstream_step_ids"], [50])
        self.assertEqual(impact["review_step_ids"], [10])
        self.assertTrue(
            any("Step 10" in w for w in validate_modified_recipe(self.base)["warnings"])
        )
        changed = remove_optional_ingredient(self.base, item.name)
        self.assertEqual(changed.instructions[3].ingredient_ids, [])
        self.assertTrue(validate_modified_recipe(changed)["valid"])
        self.assertEqual(self.base.instructions[3].ingredient_ids, [93])

    def test_removal_preserves_other_references(self):
        base, other = self.base.ingredients[0], self.base.ingredients[-1]
        base.ingredient_id, other.ingredient_id = 201, 140
        base.name = other.name = "Shared name"
        self.base.instructions[3].ingredient_ids = [201, 140]
        self.base.instructions[3].action = "Mix both together."
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            remove_optional_ingredient(self.base, other.name)
        changed = remove_optional_ingredient(self.base, 140)
        self.assertEqual(changed.instructions[3].ingredient_ids, [201])
        self.assertEqual(get_affected_steps(changed, 201)["direct_step_ids"], [40])
        self.assertTrue(validate_modified_recipe(changed)["valid"])

    def test_reference_integrity(self):
        self.base.ingredients[0].ingredient_id = 9
        self.base.instructions[0].ingredient_ids = [9]
        self.assertTrue(validate_modified_recipe(self.base)["valid"])
        for refs in ([9, 9], [999]):
            self.base.instructions[0].ingredient_ids = refs
            self.assertFalse(validate_modified_recipe(self.base)["valid"])
        self.base.instructions[0].ingredient_ids = []
        self.base.ingredients[1].ingredient_id = 9
        self.assertFalse(validate_modified_recipe(self.base)["valid"])

    def test_compare(self):
        changed = self.base.model_copy(deep=True)
        self.assertEqual(compare_recipes(self.base, changed), {})
        changed.recipe.servings = "4"
        changed.ingredients[0].quantity = "3"
        changed.ingredients.pop(2)
        changes = compare_recipes(self.base, changed)
        self.assertEqual(changes["recipe"]["servings"], {"before": "2", "after": "4"})
        self.assertEqual(changes["ingredients"]["Rice"]["quantity"]["after"], "3")
        self.assertIsNone(changes["ingredients"]["Green chillies"]["after"])
        self.assertEqual(set(changes["ingredients"]), {"Rice", "Green chillies"})
