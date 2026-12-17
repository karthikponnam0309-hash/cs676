"""
conversation.py — put two or more agents in a room and let them talk.

Two decisions are made here. Who speaks next is a free, deterministic rule
(see `next_speaker`), so it adds no API calls. When to stop is up to the
agents: one can pass with [PASS] or close the discussion with [END].
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from .agent import PersonaAgent


@dataclass
class Turn:
    """One line of dialogue."""

    speaker: str
    text: str


@dataclass
class Conversation:
    """A completed dialogue, plus the setup that produced it."""

    topic: str
    participants: List[str]
    turns: List[Turn] = field(default_factory=list)
    ended_because: str = "turn limit reached"

    def transcript(self) -> str:
        """Render as plain text, suitable for saving or printing."""
        header = f"# Conversation: {self.topic}\n\nParticipants: {', '.join(self.participants)}\n\n"
        return header + "\n\n".join(f"**{t.speaker}:** {t.text}" for t in self.turns)


def next_speaker(agents: List[PersonaAgent], turns: List[Turn], passed: set) -> PersonaAgent:
    """
    Choose who talks next.

    Someone addressed by name in the last line answers. Otherwise whoever has
    been quiet longest goes, which reduces to round-robin for a polite room.
    Agents who passed since the last spoken line are skipped.
    """
    last = turns[-1] if turns else None
    available = [a for a in agents if a.name not in passed and (last is None or a.name != last.speaker)]
    if not available:
        available = [a for a in agents if a.name not in passed]

    if last is not None:
        for agent in available:
            words = [w for w in re.findall(r"[A-Za-z]{3,}", agent.name) if w.lower() not in {"the", "mrs"}]
            if any(re.search(rf"\b{w}\b", last.text, re.IGNORECASE) for w in words):
                return agent

    def last_spoke(agent: PersonaAgent) -> int:
        return max((i for i, t in enumerate(turns) if t.speaker == agent.name), default=-1)

    return min(available, key=last_spoke)


def run_conversation(
    agents: List[PersonaAgent],
    topic: str,
    turns: int = 6,
    on_turn: Optional[Callable[[Turn], None]] = None,
) -> Conversation:
    """
    Run a conversation between the given agents.

    :param agents:  two or more PersonaAgents with different names.
    :param topic:   seeds the opening; each agent sees it as the situation.
    :param turns:   the most lines of dialogue that will be produced.
    :param on_turn: called after each line, so a UI can print as it goes.
    :return:        the conversation. If a model call fails part-way, the lines
                    said so far are kept and `ended_because` explains why.
    """
    if len(agents) < 2:
        raise ValueError("a conversation needs at least two agents")
    if len({a.name for a in agents}) != len(agents):
        raise ValueError("every participant needs a different name")

    conversation = Conversation(topic=topic, participants=[a.name for a in agents])
    # The topic is a scene-setting line that every agent sees as context.
    history: List[Turn] = [Turn(speaker="Scene", text=topic)]
    passed: set = set()

    while len(conversation.turns) < turns:
        speaker = next_speaker(agents, conversation.turns, passed)
        try:
            raw = speaker.respond(history)
        except Exception as exc:  # noqa: BLE001 - keep what has been said
            conversation.ended_because = f"{speaker.name}'s reply failed: {type(exc).__name__}: {exc}"
            break

        wants_end = "[END]" in raw
        text = raw.replace("[END]", "").replace("[PASS]", "").strip()
        if not text:
            passed.add(speaker.name)
            if len(passed) == len(agents):
                conversation.ended_because = "nobody had anything to add"
                break
            continue

        passed.clear()
        turn = Turn(speaker=speaker.name, text=text)
        history.append(turn)
        conversation.turns.append(turn)
        if on_turn is not None:
            on_turn(turn)

        # One agent cannot close a conversation nobody has had a chance to answer.
        if wants_end and len(conversation.turns) >= len(agents):
            conversation.ended_because = f"{speaker.name} closed the discussion"
            break

    return conversation


def save_transcript(conversation: Conversation, directory, filename: Optional[str] = None) -> Path:
    """Write the transcript without overwriting an earlier one."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    wanted = Path(filename or "conversation.md")
    path, number = directory / wanted, 1
    while path.exists():
        number += 1
        path = directory / f"{wanted.stem}-{number}{wanted.suffix}"
    path.write_text(conversation.transcript(), encoding="utf-8")
    return path
