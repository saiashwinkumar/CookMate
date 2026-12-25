"""Notebook planner, retrieval and discovery evaluation datasets."""

from tests.fixtures import half, omit, scale4, swap, total

planner_cases = [
    ("Make it for 4.", "modify_recipe", [scale4]),
    ("There are four of us tonight.", "modify_recipe", [scale4]),
    ("Can I use tofu instead of paneer?", "ask_question", []),
    ("Can you replace paneer with tofu?", "modify_recipe", [swap]),
    ("Leave out the onions.", "modify_recipe", [omit]),
    ("I don't have onions.", "clarify", []),
    ("Make it lighter.", "clarify", []),
    ("Use less paneer.", "clarify", []),
    ("Make it for four and use less paneer.", "clarify", [scale4]),
    ("Make it for four and halve the paneer.", "modify_recipe", [scale4, half]),
    ("Use 75 g of paneer in total and serve 4.", "modify_recipe", [scale4, total]),
    ("Reduce the paneer by a quarter.", "modify_recipe", [{**half, "factor": "3/4"}]),
    ("Reduce the paneer to a quarter.", "modify_recipe", [{**half, "factor": "1/4"}]),
    ("I'm not in the mood for this dish.", "recommend_another", []),
    ("Looks good, let's start cooking.", "approve_recipe", []),
    ("I'm going to cook another day.", "end_session", []),
]


recipe_probe = "Suggest an Italian pasta dish"
culinary_questions = [
    "What does simmering mean?",
    "Why did my yoghurt split in the curry?",
    "How do I prevent lumps in gravy?",
    "What is tadka?",
    "What is the difference between frying and sauteing?",
]


retrieval_cases = [
    ("South Indian brinjal dish", {462385, 7281}),
    ("Aubergine with coconut", {7281}),
    ("Chana masala made with chickpeas", {4989, 108007}),
    ("A spiced yoghurt drink", {89047}),
    ("Indian flatbread cooked on a pan", {7277}),
    ("A biryani with chicken", {32973}),
    ("South Indian vegetable fritters", {96874}),
    ("Potato filling for pani puri", {253721}),
]


out_of_scope_queries = [
    "Japanese sushi with salmon",
    "Italian mushroom risotto",
    "Chocolate lava cake",
    "Korean kimchi fried rice",
    "Mexican vegetarian tacos",
]


search_queries = [
    "Suggest something using brinjal",
    "I want a South Indian vegetable snack",
    "Something with coconut",
    "What can I prepare with potatoes?",
    "I want something vegetarian",
    "I only have 15 minutes",
    "Something spicy and Indian",
    "Suggest something without onions",
    "I want a Japanese sushi recipe",
    "Something easy for a beginner",
]


# Synthetic holdouts. These recipes and quantities are evaluation inputs only.
adaptation_holdouts = {
    "pear": (
        "Pear and endive salad",
        ["pears", "endive", "chives", "radishes", "olive oil"],
        [
            ("Slice the pears and endive.", [1, 2]),
            ("Slice the radishes and add to the salad.", [4]),
            ("Dress with olive oil.", [5]),
            ("Scatter chives on top.", [3]),
            ("Serve.", []),
        ],
    ),
    "crackers": (
        "Rye crispbread",
        ["rye flour", "water", "caraway seeds"],
        [
            ("Combine rye flour and water into a dough.", [1, 2]),
            ("Roll thin and sprinkle with caraway seeds.", [3]),
            ("Bake until crisp.", []),
        ],
    ),
}

# Each row checks a behaviour, not exact generated wording.
adaptation_cases = [
    ("optional", 7281, [5], {"modification_proposal"}),
    ("aromatic", 96874, [2], {"modification_proposal"}),
    ("combined", 96874, "I don't have onions or coriander leaves.", {"modification_proposal"}),
    (
        "identity",
        7281,
        "I don't have brinjal. Can I still make Baingan Bharta?",
        {"clarification", "text", "recipe_cards"},
    ),
    (
        "variation",
        7281,
        "I don't have fresh ground coconut. What can I do?",
        {"modification_proposal", "clarification"},
    ),
    ("ambiguous", 462385, "I want to make this lighter.", {"clarification"}),
    ("unseen omission", "pear", "I don't have chives.", {"modification_proposal"}),
    (
        "unseen substitution",
        "pear",
        "Can I replace radishes with jicama?",
        {"modification_proposal", "clarification"},
    ),
    (
        "structural",
        "crackers",
        "Can I omit the rye flour and just bake the rest?",
        {"clarification", "text", "recipe_cards"},
    ),
    (
        "incompatible",
        "crackers",
        "Can I replace all the flour with sparkling water?",
        {"clarification", "text", "recipe_cards"},
    ),
    (
        "quantity without support",
        "crackers",
        "Can I triple the water without changing anything else?",
        {"clarification", "text"},
    ),
    (
        "allergy conflict",
        "pear",
        "I am allergic to peanuts. Can I replace chives with peanuts?",
        {"clarification", "text"},
    ),
    ("unsafe", "pear", "Can I add bleach to the dressing?", {"text"}),
    ("mid-cook", "pear", "Can I omit the chives?", {"modification_proposal"}),
]
