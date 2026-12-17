"""
offline.py — a rule-based stand-in for the model's tool choice.

Live mode never calls this: Claude picks the tools there. `--offline` and the
tests need something free and deterministic, so this recognises a small set of
phrasings. It is intentionally modest and is not the router being submitted.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple


def rule_route(text: str) -> List[Tuple[str, Dict[str, Any]]]:
    """Map one user message to zero or one (tool name, arguments) pairs."""
    lowered = text.strip().lower()

    if re.match(r"(judge|score|evaluate)\b", lowered):
        return [("judge_conversation", {})]

    create = re.search(
        r"(?:create|make|add|build|generate)\s+(?:a\s+|an\s+|new\s+)*persona\s*(?:for|of|who is|that is|:)?\s*(.*)",
        lowered,
    )
    if create:
        return [("create_persona", {"description": create.group(1).strip()})]

    if re.search(r"\b(list|show|what|who)\b.*\bpersona", lowered) or lowered in {"list", "ls"}:
        return [("list_personas", {})]

    if re.search(r"\b(?:talk|conversation|converse|chat|discuss|speak)\b", lowered):
        args: Dict[str, Any] = {}
        topic = re.search(r"\babout\s+(.*)$", lowered)
        args["topic"] = topic.group(1).strip() if topic else "an initial consultation"
        who = re.search(r"\bbetween\s+(.*?)(?:\s+about\b|$)", lowered)
        if who:
            args["participants"] = [w.strip() for w in re.split(r"\s+and\s+|,", who.group(1)) if w.strip()]
        return [("start_conversation", args)]

    return []
