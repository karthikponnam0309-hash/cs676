"""
app.py — Streamlit front end. All behaviour lives in the personaforge package.

    uv run --with streamlit streamlit run app.py

With no ANTHROPIC_API_KEY it runs offline. On a public host, set APP_PASSWORD so
strangers cannot spend your credit.
"""

import hmac
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent / "src"))  # hosts do not install the package

from personaforge import Orchestrator, default_llm  # noqa: E402

# Caps one browser session's requests to limit cost.
MAX_REQUESTS = 15
WEB_MODEL = "claude-haiku-4-5"

load_dotenv()
st.set_page_config(page_title="PersonaForge")
st.title("PersonaForge")

offline = not os.getenv("ANTHROPIC_API_KEY")
password = os.getenv("APP_PASSWORD")
if not offline:
    if not password:
        # Without a password a public visitor could use the owner's key.
        offline = True
        st.warning("APP_PASSWORD is not set, so live mode is disabled.")
    elif not hmac.compare_digest(st.text_input("Password", type="password").encode(), password.encode()):
        st.info("Enter the password to use the live model.")
        st.stop()

if "orchestrator" not in st.session_state:
    # Each visitor gets a private folder, so personas are never shared.
    folder = Path(tempfile.mkdtemp(prefix="personaforge-"))
    llm = default_llm(offline=offline, model=WEB_MODEL)
    st.session_state.orchestrator = Orchestrator(llm=llm, persona_dir=folder)
    st.session_state.log = []
    st.session_state.requests = 0

st.caption("Offline demo: scripted replies." if offline else f"Live: {WEB_MODEL}")
st.caption("Try: create a persona doctor · create a persona patient · have them talk about the results")

for role, body in st.session_state.log:
    st.chat_message(role).markdown(body)

text = st.chat_input("Ask the stage manager", max_chars=500)
if text:
    if st.session_state.requests >= MAX_REQUESTS:
        st.error("This session has reached its request limit.")
        st.stop()
    st.session_state.requests += 1
    st.chat_message("user").markdown(text)
    lines = []

    def show_turn(turn):
        line = f"**{turn.speaker}:** {turn.text}"
        lines.append(line)
        st.chat_message("assistant").markdown(line)

    try:
        with st.spinner("Working..."):
            result = st.session_state.orchestrator.handle(text, on_turn=show_turn)
        body = "\n\n".join(lines + [result.reply])
        st.chat_message("assistant").markdown(result.reply)
    except Exception as exc:  # noqa: BLE001 - show a message, not a traceback
        body = f"Something went wrong ({type(exc).__name__}). Please try again."
        st.error(body)
    st.session_state.log += [("user", text), ("assistant", body)]
