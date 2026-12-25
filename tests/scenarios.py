"""Scripted review turns and invalid events for offline workflow experiments."""

# These are synthetic model responses, separate from the recorded planner benchmark.
clarification_turns = [
    (
        "Use less paneer.",
        {
            "decision": {
                "intent": "clarify",
                "requires_clarification": True,
                "clarification_question": "How much paneer should I use?",
            },
        },
    ),
    (
        "How much paneer is in it?",
        {
            "decision": {"intent": "ask_question", "requires_clarification": False},
            "answer": "The current recipe uses 150 g.",
        },
    ),
    (
        "Use half the paneer.",
        {
            "decision": {
                "intent": "modify_recipe",
                "requires_clarification": False,
                "operations": [
                    {"operation": "adjust_quantity", "ingredient": "paneer", "factor": "1/2"}
                ],
            },
        },
    ),
]

side_question = (
    "What does simmering mean?",
    {
        "decision": {"intent": "ask_question", "requires_clarification": False},
        "answer": "Simmering means gently cooking in liquid just below boiling.",
    },
)

pending_rejections = [
    ("accept_recipe", {}, "Resolve or cancel"),
    ("accept_proposal", {"proposal_id": "unrelated"}, "No matching proposal"),
    ("undo", {}, "Resolve or cancel"),
]


# These replace only model output. Notebook 05 still retrieves real culinary passages.
cooking_answer = {
    "answer": "Simmering means cooking in liquid just below boiling. Follow the heat cue for the current step.",
    "source_numbers": [1],
}
recovery_assessment = {
    "options": ["Stop adding hot liquid and whisk the sauce gently until smooth."],
    "reason": "Whisking helps disperse the lumps before further thickening.",
    "source_numbers": [2],
}
