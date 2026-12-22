# app.py — MedAI Streamlit app (main file path: app.py)
import streamlit as st
import torch

from space import rag
from src import config as C
from src.inference import load_inference_model, load_retriever, retrieval_query, retrieve, stream_response

st.set_page_config(page_title="MedAI — Medical QA", page_icon="🩺", layout="centered")
torch.set_num_threads(2)


@st.cache_resource(show_spinner="Loading the fine-tuned model (first start can take a few minutes)…")
def get_model():
    return load_inference_model()


@st.cache_resource(show_spinner="Loading the hybrid retriever (FAISS + BM25 + re-ranker)…")
def get_retriever():
    return load_retriever()


def show_sources(contexts):
    if not contexts:
        return
    with st.expander(f"Sources retrieved from MedQuAD ({len(contexts)})"):
        for c in contexts:
            st.markdown(f"**{c['source_question']}** — relevance {c['score']:.2f} · cosine {c['dense']:.2f}")
            st.caption(c["passage"][:300] + ("…" if len(c["passage"]) > 300 else ""))


# ---------------------------------------------------------------- UI
st.title("🩺 MedAI — Medical Question Answering")
st.caption("Qwen2.5 fine-tuned with QLoRA on MedQuAD · Hybrid RAG: FAISS + BM25 → RRF → cross-encoder re-ranking")

with st.sidebar:
    st.header("Settings")
    use_rag = st.toggle("Use RAG", value=True)
    top_k = st.slider("Passages given to the model", 1, 5, C.TOP_K)
    max_new = st.slider("Max answer length (tokens)", 64, 400, C.MAX_NEW_TOKENS, step=16)
    temp = st.slider("Temperature", 0.0, 1.0, C.TEMPERATURE, step=0.05)
    if st.button("Clear chat"):
        st.session_state.messages = []
    st.divider()
    st.warning("Educational use only — not medical advice. MedAI cannot diagnose or treat. "
               "Consult a qualified healthcare professional. In an emergency call 112 (India).")
    st.caption("Runs on a free shared CPU, so answers can take 20–60 seconds.")

model, tokenizer = get_model()
retriever = get_retriever()

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_sources(m.get("sources"))

if question := st.chat_input("Ask a medical question, e.g. What are the symptoms of iron deficiency anemia?"):
    prev_q = next((m["content"] for m in reversed(st.session_state.messages) if m["role"] == "user"), None)
    prev_a = next((m["content"] for m in reversed(st.session_state.messages) if m["role"] == "assistant"), None)

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        contexts = []
        if use_rag:
            with st.spinner("Searching MedQuAD…"):
                contexts = retrieve(retriever, retrieval_query(question, prev_q), top_k)
            if not contexts:
                st.info("No relevant MedQuAD passage was found — answering from the model alone, "
                        "so please double-check this answer.")

        # single-turn prompt (as in training): previous answers are NOT fed back, so they cannot be copied
        messages = rag.build_messages(question, contexts)
        answer = st.write_stream(stream_response(model, tokenizer, messages, max_new, temp))

        if contexts and rag.is_generic_answer(answer, prev_a):
            answer = rag.extractive_answer(contexts)
            st.markdown("---\n*The generated answer was generic, so here is the best-matching reference instead:*")
            st.markdown(answer)
        show_sources(contexts)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": contexts})
