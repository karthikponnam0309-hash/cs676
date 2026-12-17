# PersonaForge — Technical Report

CS676, Project 2.

## 1. Scope

The main extension is replacing the regex router with tool use. It is supported by
four smaller ones: private memory, better turn-taking, a judge agent, and a
Streamlit front end.

## 2. Design: what changed and why

**Tool use.** The starter matched phrases, so "create a skeptical data scientist
named Ada" failed. The model now receives four tools (create, list, converse, judge)
and may call several per request. Tool errors go back to it as error results, so it
can ask a question or recover. A request is limited to 6 model steps and 10 tool
calls. Stage manager history keeps plain text only, so trimming it can never split a
tool call from its result. The cost is at least one extra API call per request.

**Offline mode.** A free mode still needs something to choose tools, so `offline.py`
keeps a few patterns as a stand-in. Offline behaviour therefore says nothing about
how well live tool selection works.

**Memory.** Notes are stored in `memory/<persona>.json`, apart from the persona file.
The persona file is who someone is and is edited by hand; memory is what happened to
them. Each agent reads only its own notes, and only the newest five. Alternative
rejected: appending to the persona file, which would grow without limit and let one
bad summary damage the character. The note is written from the transcript, so it can
hold only what was said aloud.

**Turn-taking.** An agent named in the last line answers; otherwise the one quiet
longest speaks. Agents can pass or end the conversation. I chose a rule over a
model-based moderator because it is free and testable. It cannot tell being addressed
from being merely mentioned.

**Judge.** A separate call with no persona returns JSON, read generously. Rules also
flag AI self-reference, stage directions and speaking for someone else.

**Cost.** A 6-turn conversation between two agents with memory takes about 10 calls:
2 for the stage manager, 6 turns and 2 memory notes. `--no-memory` saves 2. Only the
opening scene and last 19 lines are re-sent.

## 3. Transcript and commentary

`transcripts/offline_session.md` shows the pipeline with a scripted model. It is
evidence of the plumbing only, not of dialogue quality.

No live run is included, so this report makes no claim about how well real
characters hold their voice, use memory or agree with the judge.

What the offline session shows working:

- Two personas were created and saved as files.
- Both conversations ran to the 6-turn limit and were kept separately.
- Each judge request returned a readable verdict (a fixed placeholder offline).

What it shows going wrong: the scripted lines ignore the topic and the speaker, so in
the second conversation the patient asks the doctor's questions. Persona names are
also cut off mid-word.

## 4. Failure analysis

### Found and fixed

| Problem in the starter | Fix |
| --- | --- |
| After one conversation, `list personas` showed a third persona, "Unnamed", which was the transcript file (reproduced) | transcripts are skipped when listing |
| Saving a second persona with the same name overwrote the first | numbered name and file |
| Partial words matched names in `find_persona` | whole words only; ambiguity is reported |
| Each transcript overwrote the previous one | numbered files |
| One failed reply lost the whole conversation | earlier lines are kept |

One mistake was introduced during this work: the offline stand-in read "judge that
conversation" as a request to start a conversation. It is fixed and has a test.

### Remaining limitations

- The judge uses the same model as the actors, so it may share their blind spots. It
  has not been compared with human ratings.
- Memory is a model summary and could record something wrongly, which then persists.
- `[PASS]` and `[END]` depend on the model following instructions.
- Breaking character is detected but not corrected.
- Text typed by a user reaches persona prompts, so a user can steer a character
  out of role.
- Offline persona names are cut at 40 characters and read oddly.
- The web request limit is per browser session, so reloading resets it. Set a spend
  limit on the API account.

These limitations come from the design and offline testing. Failures that only show
with a real model, such as drifting out of character, have not been observed or ruled
out.

## 5. Testing

56 tests run offline. Measured line coverage of `src/personaforge` is 79% overall;
memory 100%, conversation 97%, persona 95%, orchestrator 87%, observer 84%. The
terminal code (`cli.py`, `ui.py`) has no unit tests. The Claude adapter is tested
against a fake client, not the real API. The web app passed a one-off offline run
through Streamlit's test harness. The Docker image has not been built or run.

## 6. Novelty

The judge combines a model verdict with free rule checks, so obvious lapses are
reported even when the model's reply is unreadable. Memory is private per agent, so
two characters can carry different accounts of the same meeting into the next one.

## 7. AI assistance

This project was built with help from Claude (Anthropic), including code, tests and
the draft of this report.
