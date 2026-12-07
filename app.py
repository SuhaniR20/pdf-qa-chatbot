import os

import numpy as np
import streamlit as st
from fastembed import TextEmbedding
from groq import Groq
from pypdf import PdfReader

# ---------- Settings ----------
# If Groq changes/removes this model, pick a current one from console.groq.com
# and either edit this line or set the GROQ_MODEL environment variable.
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks
TOP_K = 4             # how many chunks we send to the LLM

st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 PDF Q&A Chatbot (RAG)")
st.caption("Upload a PDF and ask questions. Answers come only from your document.")


# ---------- Helpers ----------
@st.cache_resource
def load_embedder():
    # Small, free embedding model that runs on CPU (downloaded on first run)
    return TextEmbedding("BAAI/bge-small-en-v1.5")


def get_api_key():
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        return os.getenv("GROQ_API_KEY")


def embed(texts):
    vectors = np.array(list(load_embedder().embed(texts)))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def read_pdf(file):
    reader = PdfReader(file)
    pages = []
    for number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((number, text))
    return pages


def make_chunks(pages):
    chunks = []
    for page_no, text in pages:
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"page": page_no, "text": piece})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def search(question):
    query_vector = embed([question])[0]
    scores = st.session_state.vectors @ query_vector
    best = np.argsort(scores)[::-1][:TOP_K]
    return [st.session_state.chunks[i] for i in best]


def ask_llm(question, context_chunks, api_key):
    context = "\n\n".join(f"[Page {c['page']}] {c['text']}" for c in context_chunks)
    messages = [
        {
            "role": "system",
            "content": (
                "You answer questions using ONLY the context taken from a PDF. "
                "If the answer is not in the context, say you could not find it "
                "in the document. Mention page numbers when useful."
            ),
        },
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL_NAME, messages=messages, temperature=0.2
    )
    return response.choices[0].message.content


# ---------- App ----------
api_key = get_api_key()
if not api_key:
    st.error("GROQ_API_KEY not found. Add it to .streamlit/secrets.toml (local) "
             "or to the Secrets box on Streamlit Cloud.")
    st.stop()

uploaded = st.sidebar.file_uploader("Upload a PDF", type="pdf")

if uploaded is not None:
    doc_id = f"{uploaded.name}-{uploaded.size}"
    if st.session_state.get("doc_id") != doc_id:
        with st.spinner("Reading and indexing your PDF..."):
            pages = read_pdf(uploaded)
            chunks = make_chunks(pages)
            if not chunks:
                st.error("No text found. This may be a scanned PDF (images only).")
                st.stop()
            st.session_state.chunks = chunks
            st.session_state.vectors = embed([c["text"] for c in chunks])
            st.session_state.doc_id = doc_id
            st.session_state.history = []
        st.sidebar.success(f"Indexed {len(chunks)} chunks.")

    for message in st.session_state.get("history", []):
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask something about your PDF")
    if question:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                found = search(question)
                reply = ask_llm(question, found, api_key)
            st.write(reply)
            with st.expander("Sources used"):
                for c in found:
                    st.markdown(f"**Page {c['page']}**: {c['text'][:300]}...")
        st.session_state.history.append({"role": "assistant", "content": reply})
else:
    st.info("Upload a PDF from the sidebar to begin.")
