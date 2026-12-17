"""
tools.py — what the stage manager is able to do, described for the model.

The descriptions matter as much as the code: they are all Claude has when it
decides which tool to call and how to fill in the arguments.
"""

MAX_TURNS = 20

TOOLS = [
    {
        "name": "create_persona",
        "description": (
            "Create and save ONE new persona. Call it once per person, so 'two doctors and "
            "a nurse' is three calls. If the user gave no idea who to create, ask instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"description": {"type": "string", "description": "Who to create, with any traits given."}},
            "required": ["description"],
        },
    },
    {
        "name": "list_personas",
        "description": "List the saved personas with their names and roles.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "start_conversation",
        "description": (
            "Have saved personas talk to each other. Create any missing personas first. "
            "If several personas exist and it is unclear who should take part, ask."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "The situation or question to discuss."},
                "participants": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Full persona names. Omit only when exactly two personas exist.",
                },
                "turns": {"type": "integer", "minimum": 2, "maximum": MAX_TURNS, "description": "Default 6."},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "judge_conversation",
        "description": "Have an independent judge score the most recent conversation.",
        "input_schema": {"type": "object", "properties": {}},
    },
]
