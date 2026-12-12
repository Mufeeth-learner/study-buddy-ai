"""StudyBuddy AI - GenAI capstone: LLM API + prompt engineering + RAG + tools + agent."""
# Streamlit Cloud ships an old sqlite3; ChromaDB needs a newer one (no-op if unavailable).
try:
    __import__("pysqlite3")
    import sys
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import tempfile
import uuid

import streamlit as st
from groq import APIConnectionError, AuthenticationError, Groq, RateLimitError

import rag
from assistant import MODELS, MODES, StudyAssistant
from tools import Toolkit

st.set_page_config(page_title="StudyBuddy AI", page_icon="🎓")
FREE_LIMIT = 25  # messages per session when using the shared demo key


def shared_key():
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return None


# ---------- per-session state (each visitor gets a private vector DB and task DB) ----------
if "sid" not in st.session_state:
    st.session_state.sid = uuid.uuid4().hex[:10]
    st.session_state.collection = rag.new_collection()
    st.session_state.db_path = os.path.join(
        tempfile.gettempdir(), f"studybuddy_{st.session_state.sid}.db")
    st.session_state.history = []   # [{role, content, steps}]
    st.session_state.sent = 0
    st.session_state.assistant = None

toolkit = Toolkit(st.session_state.collection, st.session_state.db_path)

with st.sidebar:
    st.header("🎓 StudyBuddy AI")
    mode = st.selectbox("Mode", list(MODES))
    model = st.selectbox("Model", MODELS)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)
    own_key = st.text_input("Your own Groq API key (optional)", type="password",
                            help="Leave empty to use the shared demo key (limited messages).")

    st.subheader("📄 Your documents")
    files = st.file_uploader("Upload PDF/TXT notes", type=["pdf", "txt"],
                             accept_multiple_files=True)
    if st.button("Process documents", disabled=not files):
        with st.spinner("Chunking and embedding..."):
            total = sum(rag.add_document(st.session_state.collection, f.name, f.read())
                        for f in files)
        st.success(f"Stored {total} chunks.")
    st.caption(f"Chunks in vector DB: {st.session_state.collection.count()}")

    with st.expander("✅ Study planner (SQLite)"):
        st.text(toolkit.list_study_tasks())

    if st.button("Clear chat"):
        st.session_state.history = []
        st.session_state.assistant = None
        st.rerun()

st.title("🎓 StudyBuddy AI")
st.caption("Upload your notes, then ask questions, get quizzes, summaries, career advice, "
           "or manage your study plan. Try: *Quiz me on my notes and add 'revise unit 2' to my tasks.*")

key = own_key or shared_key()
if not key:
    st.error("No API key configured. Add GROQ_API_KEY (see README) or paste your own key.")
    st.stop()

for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("steps"):
            with st.expander(f"🔧 Agent steps ({len(m['steps'])})"):
                for s in m["steps"]:
                    st.markdown(f"**{s['tool']}** `{s['args']}`")
                    st.code(s["result"][:600])

question = st.chat_input("Ask anything...")
if question:
    with st.chat_message("user"):
        st.markdown(question)
    if not own_key and st.session_state.sent >= FREE_LIMIT:
        st.warning("Demo limit reached. Paste your own free Groq API key in the sidebar to continue.")
        st.stop()
    if st.session_state.assistant is None:
        st.session_state.assistant = StudyAssistant(Groq(api_key=key), toolkit, model, temperature)
    agent = st.session_state.assistant
    agent.client, agent.toolkit = Groq(api_key=key), toolkit
    agent.model, agent.temperature = model, temperature
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer, steps = agent.run(question, mode)
            st.session_state.sent += 1
            st.session_state.history.append({"role": "user", "content": question})
            st.session_state.history.append(
                {"role": "assistant", "content": answer, "steps": steps})
            st.rerun()
        except AuthenticationError:
            st.error("Invalid API key.")
        except RateLimitError:
            st.error("Rate limit reached. Wait a moment and retry.")
        except APIConnectionError:
            st.error("Network problem. Please retry.")
