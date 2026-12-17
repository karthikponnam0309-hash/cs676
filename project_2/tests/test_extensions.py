"""Tests for tool use, memory, the judge, turn-taking and failure handling."""

from types import SimpleNamespace

import pytest

from personaforge import (
    AmbiguousPersona,
    Orchestrator,
    PersonaSpec,
    agent_from_spec,
    find_breaks,
    find_persona,
    judge,
    list_personas,
    load_memories,
    run_conversation,
    save_persona,
    save_transcript,
)
from personaforge.conversation import Conversation, Turn
from personaforge.llm import ClaudeLLM, ScriptedLLM, ToolCall, ToolReply
from personaforge.memory import MAX_NOTES, remember


def spec(name, role="x"):
    return PersonaSpec(name=name, role=role, summary="", body=f"# {name}")


def agents(llm, *names):
    return [agent_from_spec(spec(n), llm) for n in names]


def asks(*calls, text=""):
    """A scripted model decision."""
    return ToolReply(text, [ToolCall(f"id{i}", n, a) for i, (n, a) in enumerate(calls)], "blocks")


def test_model_can_chain_several_tools(tmp_path):
    llm = ScriptedLLM(
        replies=["---\nname: Ana Ray\nrole: nurse\nsummary: s\n---\nbody"],
        tool_script=[
            asks(("create_persona", {"description": "a nurse"}), ("create_persona", {"description": "a nurse"})),
            asks(("list_personas", {})),
            asks(text="Done."),
        ],
    )
    result = Orchestrator(llm, tmp_path).handle("two nurses please, then show me")
    assert {s.name for s in list_personas(tmp_path)} == {"Ana Ray", "Ana Ray 2"}
    assert "2 persona(s)" in result.reply and result.reply.endswith("Done.")


def test_tool_errors_are_sent_back_to_the_model(tmp_path):
    seen = []

    class Recording(ScriptedLLM):
        def chat_with_tools(self, system, messages, tools):
            seen.append(list(messages))
            return super().chat_with_tools(system, messages, tools)

    llm = Recording(tool_script=[asks(("nonsense", {})), asks(text="ok")])
    Orchestrator(llm, tmp_path).handle("hi")
    assert seen[1][-1]["content"][0]["is_error"] is True
    assert seen[1][-1]["content"][0]["tool_use_id"] == "id0"


def test_runaway_tool_loop_stops(tmp_path):
    llm = ScriptedLLM(tool_script=[asks(("list_personas", {})) for _ in range(50)])
    assert "stopped" in Orchestrator(llm, tmp_path).handle("loop").reply


def test_turns_are_clamped_and_extra_personas_need_names(tmp_path):
    for name in ["A One", "B Two", "C Three"]:
        save_persona(spec(name), tmp_path)
    llm = ScriptedLLM(
        tool_script=[
            asks(("start_conversation", {"topic": "t"})),
            asks(("start_conversation", {"topic": "t", "participants": ["A One", "B Two"], "turns": 999})),
            asks(),
        ]
    )
    result = Orchestrator(llm, tmp_path, use_memory=False).handle("talk")
    assert "Who should talk?" in result.reply
    assert len(result.conversation.turns) == 20


def test_save_never_overwrites(tmp_path):
    first = save_persona(spec("Maria"), tmp_path)
    second = save_persona(spec("Maria"), tmp_path)
    assert first != second and first.exists() and second.exists()


def test_partial_words_do_not_match_and_shared_roles_are_ambiguous(tmp_path):
    save_persona(spec("Dorothy Vale", "doctor"), tmp_path)
    save_persona(spec("Sam Reyes", "doctor"), tmp_path)
    assert find_persona("Dor", tmp_path) is None
    assert find_persona("Dorothy", tmp_path).name == "Dorothy Vale"
    with pytest.raises(AmbiguousPersona):
        find_persona("the doctor", tmp_path)


def test_transcripts_are_not_personas_and_are_not_overwritten(tmp_path):
    save_persona(spec("Maria"), tmp_path)
    convo = Conversation("t", ["Maria"], [Turn("Maria", "hi")])
    assert save_transcript(convo, tmp_path) != save_transcript(convo, tmp_path)
    assert [s.name for s in list_personas(tmp_path)] == ["Maria"]


def test_addressed_agent_answers_next():
    llm = ScriptedLLM(replies=["Cara, what do you think?", "Fine."])
    convo = run_conversation(agents(llm, "Al", "Bea", "Cara"), "t", turns=2)
    assert [t.speaker for t in convo.turns] == ["Al", "Cara"]


def test_pass_end_and_failure():
    quiet = run_conversation(agents(ScriptedLLM(replies=["[PASS]"]), "Al", "Bea"), "t")
    assert quiet.turns == [] and "nobody" in quiet.ended_because

    done = run_conversation(agents(ScriptedLLM(replies=["Hello", "Bye [END]"]), "Al", "Bea"), "t")
    assert len(done.turns) == 2 and done.turns[-1].text == "Bye"

    class Flaky(ScriptedLLM):
        def complete(self, *args, **kwargs):
            if self.calls:
                raise ConnectionError("offline")
            return super().complete(*args, **kwargs)

    partial = run_conversation(agents(Flaky(), "Al", "Bea"), "t")
    assert len(partial.turns) == 1 and "ConnectionError" in partial.ended_because


def test_last_message_is_always_from_the_user():
    llm = ScriptedLLM()
    agents(llm, "Al")[0].respond([Turn("Scene", "s"), Turn("Al", "me again")])
    assert llm.calls[0]["messages"][-1]["role"] == "user"


def test_memory_is_private_capped_and_reaches_the_prompt(tmp_path):
    llm = ScriptedLLM(replies=[f"note {i}" for i in range(10)])
    al, bea = agents(llm, "Al", "Bea")
    for _ in range(MAX_NOTES + 2):
        remember(al, Conversation("t", ["Al", "Bea"]), tmp_path)
    notes = load_memories(tmp_path, "al")
    assert len(notes) == MAX_NOTES and notes[-1] == "note 6"
    assert load_memories(tmp_path, bea.spec.slug()) == []
    al.memories = notes
    assert "note 6" in al.system_prompt()


def test_damaged_memory_file_is_ignored(tmp_path):
    (tmp_path / "memory").mkdir()
    (tmp_path / "memory" / "al.json").write_text("{oops")
    assert load_memories(tmp_path, "al") == []


def test_judge_parses_json_and_survives_garbage():
    convo = Conversation("t", ["Al", "Bea"], [Turn("Al", "*sighs* As an AI, hello")])
    good = judge(convo, ScriptedLLM(replies=['```json\n{"topic_addressed": true, "in_character": 2, "breaks": []}\n```']))
    assert good.in_character == 2 and good.topic_addressed and len(good.breaks) == 2
    bad = judge(convo, ScriptedLLM(replies=["no idea"]))
    assert bad.in_character is None and len(bad.breaks) == 2
    assert find_breaks(Conversation("t", ["Al", "Bea"], [Turn("Al", "Bea: yes")]))


def test_claude_adapter_reads_tool_calls_and_counts_tokens():
    """Uses a fake client, so the live request shape is checked without a key."""
    block = SimpleNamespace(type="tool_use", id="t1", name="list_personas", input={})
    response = SimpleNamespace(
        content=[block], stop_reason="tool_use", usage=SimpleNamespace(input_tokens=7, output_tokens=3)
    )
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kwargs: response))
    llm = ClaudeLLM(_client=client)
    reply = llm.chat_with_tools("s", [{"role": "user", "content": "x"}], [])
    assert reply.tool_calls[0].name == "list_personas"
    assert (llm.calls_made, llm.input_tokens, llm.output_tokens) == (1, 7, 3)


def test_offline_judge_request_does_not_start_a_conversation(tmp_path):
    result = Orchestrator(ScriptedLLM(), tmp_path).handle("judge that conversation")
    assert result.conversation is None and "no conversation to judge" in result.reply
