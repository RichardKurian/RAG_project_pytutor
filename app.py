"""Streamlit chat UI for the RAG chatbot. Run with:  streamlit run app.py"""
import os

import streamlit as st

import rag

APP_TITLE = "🐍 PyTutor: Python Learning Assistant"
APP_DESCRIPTION = (
    "Ask me anything about Python! I'm a beginner-friendly RAG chatbot: "
    "my answers come from real Python learning materials, and I show which documents I used."
)
EXAMPLES = [
    "What is a variable in Python?",
    "How do I write a for loop?",
    "What is the difference between a list and a tuple?",
    "How do I define a function in Python?",
    "how do i fix an indentation eror",
    "wat is a dictonary",
]

st.set_page_config(page_title="PyTutor", page_icon="🐍")


def get_api_key():
    """Read the key from an environment variable or .streamlit/secrets.toml."""
    key = os.environ.get("NVIDIA_API_KEY")
    if key:
        return key
    try:
        return st.secrets["NVIDIA_API_KEY"]
    except Exception:
        return None


@st.cache_resource(show_spinner="Loading the knowledge base (first run builds it, ~2-5 min)...")
def load(api_key: str):
    embeddings = rag.make_embeddings(api_key)
    store = rag.load_vectorstore(embeddings)
    return rag.make_chat(api_key), store


st.title(APP_TITLE)
st.caption(APP_DESCRIPTION)

api_key = get_api_key()
if not api_key:
    st.error(
        "NVIDIA_API_KEY is not set. Get a free key at build.nvidia.com, then put it in "
        "`.streamlit/secrets.toml` (locally) or App settings → Secrets (Streamlit Cloud). "
        "See the README."
    )
    st.stop()

try:
    chat, store = load(api_key)
except FileNotFoundError as e:
    st.error(f"{e} See the README for where to put your documents.")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.markdown("### How it works")
    st.markdown(
        "1. Your question is turned into an embedding\n"
        "2. The most similar chunks of the documents are retrieved\n"
        "3. The LLM answers using only those chunks\n"
        "4. Sources are shown under each answer"
    )
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

# Replay the conversation so far
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

pending = st.session_state.pop("pending", None)

# Example questions on an empty chat
if not st.session_state.messages and not pending:
    st.markdown("**Try one of these:**")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}"):
            st.session_state.pending = ex
            st.rerun()

prompt = st.chat_input("Ask me anything about Python...") or pending

if prompt:
    history = list(st.session_state.messages)
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply = rag.answer(chat, store, prompt, history)
            except Exception as e:
                reply = f"⚠️ Something went wrong ({type(e).__name__}: {str(e)[:150]})"
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
