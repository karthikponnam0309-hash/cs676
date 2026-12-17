"""
Produce the submission transcript, judge verdict and token counts.

    uv run scripts/make_transcript.py              # live, costs a few cents or less on Haiku
    uv run scripts/make_transcript.py --offline    # free, scripted
"""

import argparse
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from personaforge import Orchestrator, default_llm

REQUESTS = [
    "create a persona patient with chronic back pain who distrusts doctors",
    "create a persona doctor who is direct and running forty minutes late",
    "have them talk about the MRI results",
    "judge that conversation",
    "have them talk about what was decided last time",
    "judge that conversation",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--model", default="claude-haiku-4-5")
    args = parser.parse_args()
    load_dotenv()

    llm = default_llm(offline=args.offline, model=args.model)
    mode = "offline" if args.offline else "live"
    lines = [f"# PersonaForge {mode} session", "", f"Model: {'scripted stub' if args.offline else args.model}"]
    with tempfile.TemporaryDirectory() as folder:
        app = Orchestrator(llm=llm, persona_dir=Path(folder))
        for request in REQUESTS:
            result = app.handle(request)
            lines += ["", f"## you: {request}", "", result.reply.replace(folder, "temp")]
            if result.conversation:
                lines += ["", result.conversation.transcript()]
        for path in sorted(Path(folder).glob("*.md")):
            text = path.read_text(encoding="utf-8")
            if not text.startswith("# Conversation:"):
                lines += ["", f"## Persona file: {path.name}", "", "~~~", text, "~~~"]
        for path in sorted(Path(folder).glob("memory/*.json")):
            lines += ["", f"## Memory: {path.name}", "", "~~~", path.read_text(encoding="utf-8"), "~~~"]

    if not args.offline:
        lines += ["", f"API calls: {llm.calls_made}; input tokens: {llm.input_tokens}; output tokens: {llm.output_tokens}"]
    out = Path("transcripts") / f"{mode}_session.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
