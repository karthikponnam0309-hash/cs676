"""
orchestrator.py — the agent you talk to.

The model is given the tools in tools.py and decides what to call. This module
runs what it asks for, sends the results back, and repeats until the model is
done. There is no phrase matching here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .agent import agent_from_spec
from .conversation import Conversation, Turn, run_conversation, save_transcript
from .llm import LLM, ToolCall
from .memory import load_memories, remember
from .observer import judge
from .persona import (
    DEFAULT_PERSONA_DIR,
    PersonaSpec,
    find_persona,
    generate_persona,
    list_personas,
    save_persona,
)
from .tools import MAX_TURNS, TOOLS

_STAGE_MANAGER_SYSTEM = """You are the stage manager of a persona simulation workshop.
The user builds fictional characters and has them talk to each other. Use your tools
to do what they ask, including several steps in one request. Ask a short clarifying
question when you cannot tell who to create or who should talk. The interface already
shows tool results and dialogue, so do not repeat them. Be brief."""

# Bounds on one user request, so a confused model cannot run up a bill.
MAX_STEPS = 6
MAX_TOOL_CALLS = 10
# How many past exchanges the stage manager keeps.
HISTORY_LIMIT = 12


@dataclass
class Result:
    """What the orchestrator did, in a form the UI can render."""

    reply: str
    events: List[str] = field(default_factory=list)
    conversation: Optional[Conversation] = None


class Orchestrator:
    """Runs the tool-use loop between the user, the model and the package."""

    def __init__(self, llm: LLM, persona_dir: Path = DEFAULT_PERSONA_DIR, use_memory: bool = True) -> None:
        self.llm = llm
        self.persona_dir = Path(persona_dir)
        self.use_memory = use_memory
        self.history: List[dict] = []  # plain text exchanges only
        self.last_conversation: Optional[Conversation] = None

    # -- tools: each returns the text that the model and the user both see ----

    def _create_persona(self, args: Dict[str, Any], result: Result) -> str:
        spec = generate_persona(str(args.get("description", "")), self.llm)
        result.events.append(f"wrote {save_persona(spec, self.persona_dir)}")
        return f"Created **{spec.name}** ({spec.role}) — {spec.summary}"

    def _list_personas(self, args: Dict[str, Any], result: Result) -> str:
        specs = list_personas(self.persona_dir)
        if not specs:
            return "No personas yet. Try: create a persona patient"
        lines = [f"- **{s.name}** ({s.role}) — {s.summary}" for s in specs]
        return f"{len(specs)} persona(s) in `{self.persona_dir}`:\n" + "\n".join(lines)

    def _pick_participants(self, names: List[str]) -> List[PersonaSpec]:
        if not names:
            specs = list_personas(self.persona_dir)
            if len(specs) < 2:
                raise ValueError("I need at least two personas before they can talk. Create another one first.")
            if len(specs) > 2:
                raise ValueError("Who should talk? Name them: " + ", ".join(s.name for s in specs))
            return specs
        specs = []
        for name in names:
            found = find_persona(str(name), self.persona_dir)
            if found is None:
                raise ValueError(f"I couldn't find a persona matching '{name}'.")
            if found not in specs:
                specs.append(found)
        if len(specs) < 2:
            raise ValueError("I need at least two different personas.")
        return specs

    def _start_conversation(self, args: Dict[str, Any], result: Result) -> str:
        names = args.get("participants") or []
        specs = self._pick_participants([names] if isinstance(names, str) else list(names))
        topic = str(args.get("topic") or "an initial meeting")
        try:
            turns = max(2, min(MAX_TURNS, int(args.get("turns") or 6)))
        except (TypeError, ValueError):
            turns = 6

        agents = [agent_from_spec(s, self.llm) for s in specs]
        if self.use_memory:
            for agent in agents:
                agent.memories = load_memories(self.persona_dir, agent.spec.slug())
        if self._on_start is not None:
            self._on_start(topic)
        conversation = run_conversation(agents, topic=topic, turns=turns, on_turn=self._on_turn)
        if not conversation.turns:
            raise RuntimeError(f"Nothing was said ({conversation.ended_because}).")

        self.last_conversation = result.conversation = conversation
        result.events.append(f"wrote {save_transcript(conversation, self.persona_dir)}")
        if self.use_memory:
            for agent in agents:
                try:
                    result.events.append(f"wrote {remember(agent, conversation, self.persona_dir)}")
                except Exception as exc:  # noqa: BLE001 - the conversation is already saved
                    result.events.append(f"memory not saved for {agent.name}: {exc}")
        who = " and ".join(s.name for s in specs)
        return f"{len(conversation.turns)} turns between {who} ({conversation.ended_because})."

    def _judge_conversation(self, args: Dict[str, Any], result: Result) -> str:
        if self.last_conversation is None:
            raise ValueError("There is no conversation to judge yet.")
        return judge(self.last_conversation, self.llm).to_markdown()

    def _run_tool(self, call: ToolCall, result: Result) -> tuple[str, bool]:
        """Run one tool call. Failures go back to the model as error results."""
        handler = {
            "create_persona": self._create_persona,
            "list_personas": self._list_personas,
            "start_conversation": self._start_conversation,
            "judge_conversation": self._judge_conversation,
        }.get(call.name)
        if handler is None:
            return f"Unknown tool: {call.name}", True
        try:
            return handler(call.input, result), False
        except (ValueError, RuntimeError, OSError) as exc:
            return str(exc), True
        except Exception as exc:  # noqa: BLE001 - e.g. an API error inside a tool
            return f"{call.name} failed: {type(exc).__name__}: {exc}", True

    # -- the loop -----------------------------------------------------------

    def handle(
        self,
        text: str,
        on_turn: Optional[Callable[[Turn], None]] = None,
        on_start: Optional[Callable[[str], None]] = None,
    ) -> Result:
        """Let the model act on one user message."""
        if not text.strip():
            return Result(reply="Tell me what you would like to do.")
        self._on_turn, self._on_start = on_turn, on_start
        result = Result(reply="")
        messages = self.history + [{"role": "user", "content": text.strip()}]
        said: List[str] = []
        calls_run = 0

        for _ in range(MAX_STEPS):
            try:
                reply = self.llm.chat_with_tools(_STAGE_MANAGER_SYSTEM, messages, TOOLS)
            except Exception as exc:
                if not said:
                    raise
                said.append(f"(The model could not be reached after that: {type(exc).__name__}.)")
                break
            if reply.text:
                said.append(reply.text)
            if not reply.tool_calls:
                break

            outputs = []
            for call in reply.tool_calls:
                if calls_run >= MAX_TOOL_CALLS:
                    output, failed = "Tool call limit reached for this request.", True
                else:
                    output, failed = self._run_tool(call, result)
                    calls_run += 1
                said.append(output)
                outputs.append({"type": "tool_result", "tool_use_id": call.id, "content": output, "is_error": failed})
            messages += [
                {"role": "assistant", "content": reply.content},
                {"role": "user", "content": outputs},
            ]
        else:
            said.append("I stopped after several steps. Tell me what to do next.")

        result.reply = "\n\n".join(said) or "I did not get a response. Please try rephrasing."
        # Storing plain text keeps tool blocks from being cut in half by the limit.
        self.history += [{"role": "user", "content": text.strip()}, {"role": "assistant", "content": result.reply}]
        self.history = self.history[-HISTORY_LIMIT * 2 :]
        return result
