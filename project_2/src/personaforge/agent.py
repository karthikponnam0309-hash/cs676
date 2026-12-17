"""
agent.py — markdown file + model = an agent with its own mind.

This is the smallest interesting idea in the package. A `PersonaAgent` holds a
`PersonaSpec` (which came from a `.md` file) and an `LLM`. When you ask it to
speak, it builds a system prompt out of that markdown and sends the transcript
so far. The persona file *is* the agent's brain — nothing else distinguishes
the doctor from the patient.

The transcript is passed in rather than stored. What an agent remembers from
earlier conversations is a separate list of private notes (see memory.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .llm import LLM
from .persona import PersonaSpec

# Wrapped around the persona markdown to put the model in character and keep it
# from narrating. Without the last two rules models tend to write stage
# directions and answer for everyone in the room.
_IN_CHARACTER_TEMPLATE = """You are role-playing a character in a simulated conversation.

Everything between the markers below defines who you are. Inhabit it completely:
speak in this person's voice, hold their opinions, want what they want.

=== BEGIN CHARACTER ===
{persona}
=== END CHARACTER ===

Rules:
- Speak only as {name}. Never speak for anyone else.
- Reply with dialogue only. No stage directions, no asterisks, no narration.
- Stay in character even if the conversation goes somewhere unexpected.
- Keep replies to a few sentences unless the moment genuinely calls for more.
- You are {name}. Do not mention that you are an AI or a simulation.
- If you truly have nothing to add, reply with exactly [PASS].
- If the matter is settled and you are saying goodbye, end your reply with [END]."""

_MEMORY_TEMPLATE = """

Your private memories of earlier conversations (only you know these):
{notes}"""

# Older turns are dropped to cap the cost of long conversations.
HISTORY_WINDOW = 20


@dataclass
class PersonaAgent:
    """One character in a conversation."""

    spec: PersonaSpec
    llm: LLM
    memories: List[str] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.spec.name

    def system_prompt(self) -> str:
        """The persona markdown, wrapped in the in-character instructions."""
        prompt = _IN_CHARACTER_TEMPLATE.format(persona=self.spec.body, name=self.spec.name)
        if self.memories:
            prompt += _MEMORY_TEMPLATE.format(notes="\n".join(f"- {m}" for m in self.memories))
        return prompt

    def respond(self, transcript: List["Turn"], max_tokens: int = 4096) -> str:  # noqa: F821
        """
        Produce this character's next line.

        The transcript is rewritten from this agent's point of view: its own past
        lines become `assistant` turns and everyone else's become `user` turns.
        That is what makes the model feel like a participant rather than an
        observer reading a script.
        """
        messages: List[dict] = []
        recent = transcript
        if len(transcript) > HISTORY_WINDOW:  # always keep the opening scene
            recent = transcript[:1] + transcript[-(HISTORY_WINDOW - 1):]
        for turn in recent:
            if turn.speaker == self.name:
                messages.append({"role": "assistant", "content": turn.text})
            else:
                messages.append({"role": "user", "content": f"{turn.speaker}: {turn.text}"})

        # The API requires the first message to be from the user, and consecutive
        # same-role turns get merged, so an empty or assistant-first transcript
        # needs an opener.
        if not messages or messages[0]["role"] != "user":
            messages.insert(0, {"role": "user", "content": "(begin the conversation)"})

        # The API expects a user message last. The same agent can be asked twice
        # in a row if the others passed.
        if messages[-1]["role"] != "user":
            messages.append({"role": "user", "content": "(continue)"})

        reply = self.llm.complete(self.system_prompt(), messages, max_tokens=max_tokens).strip()
        # Models sometimes copy the "Name:" prefix they see on other lines.
        return reply.removeprefix(f"{self.name}:").strip()


def agent_from_spec(spec: PersonaSpec, llm: LLM) -> PersonaAgent:
    """Convenience constructor, so callers don't import the dataclass directly."""
    return PersonaAgent(spec=spec, llm=llm)
