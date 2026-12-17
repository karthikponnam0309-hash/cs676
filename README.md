# PersonaForge (CS676 Project 2)

Create characters as markdown files, have them talk to each other, and have an
independent judge score the result. You talk to a stage manager that uses Claude
tool use to decide what to do.

## Run it

    uv sync
    uv run main.py --offline      # free, scripted replies
    cp .env.example .env          # add ANTHROPIC_API_KEY (Windows: copy)
    uv run main.py --model claude-haiku-4-5
    uv run pytest                 # offline tests

Flags: `--offline`, `--model`, `--persona-dir`, `--no-memory`.

## Web app

    uv run --with streamlit streamlit run app.py

Offline without a key. Live mode needs both `ANTHROPIC_API_KEY` and `APP_PASSWORD`.

To deploy free on Streamlit Community Cloud, choose this repository, set the app
file to `project_2/app.py`, and add both values at the top level of the Secrets box.
`requirements.txt` sits next to `app.py`.

## Container

    docker build -t personaforge .
    docker run -p 8501:8501 --env-file .env personaforge

`.env` must hold plain `NAME=value` lines without quotes. Then open http://localhost:8501.

## Use as a library

```python
from personaforge import default_llm, generate_persona, agent_from_spec, run_conversation, judge

llm = default_llm(model="claude-haiku-4-5")  # needs ANTHROPIC_API_KEY in the environment
people = [generate_persona(d, llm) for d in ("a worried tenant", "a tired landlord")]
talk = run_conversation([agent_from_spec(p, llm) for p in people], "a broken heater")
print(talk.transcript(), judge(talk, llm).to_markdown(), sep="\n\n")
```

## Files

| File | Job |
| --- | --- |
| `orchestrator.py`, `tools.py` | tool-use loop and tool descriptions |
| `memory.py` | private notes per persona |
| `observer.py` | AI judge and rule-based character checks |
| `conversation.py` | speaker choice, pass, end, partial failure |
| `persona.py`, `agent.py`, `llm.py` | personas, agents, model adapters |
| `offline.py` | rule-based stand-in used only offline and in tests |

The design and failure analysis are in [REPORT.md](REPORT.md).
