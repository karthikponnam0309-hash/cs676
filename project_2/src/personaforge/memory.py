"""
memory.py — what each persona remembers between conversations.

Memory lives in `<persona dir>/memory/<slug>.json`, not in the persona file.
The persona file is who someone is and is meant to be edited by a person; memory
is what happened to them and is written by the program. Keeping them apart means
a bad note can be deleted without damaging the character, and each agent only
ever reads its own file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from .agent import PersonaAgent
from .conversation import Conversation

# Only the newest notes are kept, so the system prompt cannot grow without limit.
MAX_NOTES = 5

_NOTE_SYSTEM = """Write a private memory note for one participant of a conversation.
In at most three sentences, in the first person, record what they learned, what was
decided, and what is still open. Include only what was said aloud. Output the note only."""


def _path(directory: Path, slug: str) -> Path:
    return Path(directory) / "memory" / f"{slug}.json"


def load_memories(directory: Path, slug: str) -> List[str]:
    """This persona's notes, oldest first. A damaged file counts as empty."""
    try:
        notes = json.loads(_path(directory, slug).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [n for n in notes if isinstance(n, str)] if isinstance(notes, list) else []


def remember(agent: PersonaAgent, conversation: Conversation, directory: Path) -> Path:
    """Summarise a conversation from one agent's side and save it. One model call."""
    request = f"Participant: {agent.name}\n\n{conversation.transcript()}"
    note = agent.llm.complete(_NOTE_SYSTEM, [{"role": "user", "content": request}], max_tokens=4096)
    path = _path(directory, agent.spec.slug())
    path.parent.mkdir(parents=True, exist_ok=True)
    notes = load_memories(directory, agent.spec.slug()) + [note.strip()]
    path.write_text(json.dumps(notes[-MAX_NOTES:], indent=2), encoding="utf-8")
    return path
