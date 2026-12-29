"""Streamlit UI: upload a PDF, chat with it, optionally listen to the answers."""
from __future__ import annotations

import hashlib
import logging
import os
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import llm_client as llm
import rag_engine as rag

load_dotenv(Path(__file__).with_name(".env"))  # keys set in the terminal take priority
log = logging.getLogger("pdf_chat")
st.set_page_config(page_title="PDF Chatbot", page_icon="📄")

state = st.session_state
state.setdefault("messages", [])
state.setdefault("index", None)
state.setdefault("doc_hash", None)
state.setdefault("autoplay", None)


@st.cache_resource(show_spinner="Loading the embedding model (the first run downloads it)...")
def get_embedder():
    return rag.load_embedder()  # one copy shared by all sessions


@st.cache_data(ttl=3600, show_spinner=False)
def live_free_models() -> list[str]:
    return llm.fetch_free_models()


def markdown_safe(text: str) -> str:
    """Stop prices such as $5 and $10 being rendered as maths, leaving code untouched."""
    parts = re.split(r"(```.*?(?:```|$)|`[^`\n]*`)", text, flags=re.S)
    return "".join(p if i % 2 else p.replace("$", r"\$") for i, p in enumerate(parts))


def make_audio(message: dict, voice: str) -> bool:
    try:
        message["audio"] = llm.synthesize(message["content"], voice)
        return True
    except Exception:
        log.exception("text-to-speech failed")
        message["audio_error"] = "Audio could not be generated. The text answer is unaffected."
        return False


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("📄 Document")
    upload = st.file_uploader("Upload a PDF", type="pdf")

    st.header("🤖 Model")
    provider = st.selectbox("Provider", list(llm.PROVIDERS))
    models: list[str] = []
    if provider == "OpenRouter":
        base_url = llm.PROVIDERS[provider]
        try:
            options = live_free_models()
        except Exception:
            options = llm.FALLBACK_FREE_MODELS
            st.caption("Could not fetch the live model list; showing a saved one.")
        choice = st.selectbox("Free model", options)
        custom = st.text_input("Or a custom model ID", key="custom_openrouter").strip()
        models = [custom or choice]
        if models[0].endswith(":free"):
            models.append("openrouter/free")  # automatic fallback, still free
    else:
        base_url = st.text_input("Base URL", llm.PROVIDERS[provider])
        model = st.text_input("Model ID", "free/glm-5.3-flash", key="custom_apinex").strip()
        models = [model] if model else []
        st.caption("ApiNex is a third-party gateway. Don't send it confidential documents "
                   "unless you trust its data handling.")

    # A separate widget per provider, so one provider's key is never sent to the other.
    api_key = st.text_input(f"{provider} API key", type="password", key=f"key_{provider}")
    if not api_key and base_url == llm.PROVIDERS[provider]:
        api_key = os.getenv(f"{provider.upper()}_API_KEY", "").strip()
        if api_key:
            st.caption("Using the key from .env or the environment.")

    st.header("🔊 Voice")
    read_aloud = st.toggle("Read Answers Aloud")
    voice = llm.VOICES[st.selectbox("Voice", list(llm.VOICES))]

    if st.button("Clear chat", width="stretch"):
        state.messages, state.autoplay = [], None

# ---------------------------------------------------------------- indexing
if upload is None:
    if state.doc_hash:
        state.index, state.doc_hash, state.messages = None, None, []
else:
    data = upload.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    if digest != state.doc_hash:  # only new content is indexed
        state.index, state.messages, state.doc_hash = None, [], digest
        state.index_error = ""
        bar = st.progress(0.0, "Reading the PDF...")
        try:
            state.index = rag.build_index(data, get_embedder(), lambda f: bar.progress(f, "Embedding..."))
        except rag.PDFError as exc:
            state.index_error = str(exc)
        except Exception:
            log.exception("indexing failed")
            state.index_error = "Indexing failed (see the terminal log). It is retried on your next action."
            state.doc_hash = None
        bar.empty()

# ---------------------------------------------------------------- chat
st.title("PDF Document Chatbot")
if state.index:
    st.caption(f"Indexed {state.index.page_count} pages with text, {len(state.index.chunks)} chunks.")
elif upload is not None and state.get("index_error"):
    st.error(state.index_error)
else:
    st.info("Upload a PDF in the sidebar to start.")

for position, message in enumerate(state.messages):
    with st.chat_message(message["role"]):
        st.markdown(markdown_safe(message["content"]))
        if message["role"] != "assistant" or message.get("error"):
            continue
        for notice in message.get("notices", []):
            st.caption(notice)
        if message.get("warning"):
            st.warning(message["warning"])
        if message.get("sources"):
            with st.expander("Retrieved passages"):
                for chunk in message["sources"]:
                    st.caption(f"Page {chunk.page}")
                    st.text(chunk.text)
        if not message.get("audio") and st.button("🔊 Listen", key=f"listen_{position}"):
            with st.spinner("Creating audio..."):
                if make_audio(message, voice):
                    state.autoplay = position
        if message.get("audio"):
            st.audio(message["audio"], format="audio/mpeg", autoplay=state.autoplay == position)
        elif message.get("audio_error"):
            st.caption(message["audio_error"])
state.autoplay = None  # play each answer automatically only once

question = st.chat_input("Ask about the PDF", disabled=state.index is None)
if question and question.strip():
    if not api_key or not models:
        st.error("Enter an API key and a model ID in the sidebar.")
        st.stop()

    # Only complete question/answer pairs go back to the model.
    history = []
    for user, reply in zip(state.messages, state.messages[1:]):
        if user["role"] == "user" and reply["role"] == "assistant" and not reply.get("error"):
            history += [user, reply]
    previous = history[-2]["content"] if history else ""

    state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(markdown_safe(question))

    reply = {"role": "assistant", "content": "", "notices": []}
    with st.chat_message("assistant"):
        box = st.empty()
        box.markdown("_Searching the document..._")
        try:
            chunks = state.index.retrieve(question, previous)
            overview = rag.is_overview_question(question)
            client = llm.make_client(api_key, base_url)
            messages = llm.build_messages(question, chunks, history, overview)
            for kind, value in llm.stream_answer(client, models, messages):
                if kind == "notice":
                    reply["notices"].append(value)
                    continue
                reply["content"] += value
                box.markdown(markdown_safe(reply["content"]) + " ▌")
            box.markdown(markdown_safe(reply["content"]))
            reply["sources"] = chunks
            reply["warning"] = llm.check_answer(reply["content"], {c.page for c in chunks})
            if overview:
                reply["notices"].append("Based on passages sampled across the PDF, not the full text.")
        except llm.LLMError as exc:
            reply["content"] = f"{reply['content']}\n\n⚠️ {exc}".strip()
            reply["error"] = True
        except Exception:
            log.exception("answering failed")
            reply["content"] = "⚠️ Something went wrong. See the terminal log."
            reply["error"] = True

    state.messages.append(reply)  # saved before audio, so a slow voice service cannot lose it
    if read_aloud and not reply.get("error"):
        with st.spinner("Creating audio..."):
            if make_audio(reply, voice):
                state.autoplay = len(state.messages) - 1
    st.rerun()