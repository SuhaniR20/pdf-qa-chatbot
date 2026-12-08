import os

import groq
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
TOP_K = 4             # default number of chunks sent to the LLM
HISTORY_MESSAGES = 6  # recent chat messages sent to the LLM for follow-ups

st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 PDF Q&A Chatbot (RAG)")
st.caption("Upload PDFs and ask questions. Answers come from your documents.")


# ---------- Helpers ----------
@st.cache_resource
def load_embedder():
    # Small, free embedding model that runs on CPU (downloaded on first run)
    return TextEmbedding("BAAI/bge-small-en-v1.5")


def get_api_key():
    try:
        key = st.secrets["GROQ_API_KEY"]
    except Exception:
        key = os.getenv("GROQ_API_KEY")
    # A stray space or newline in the key can break the request
    return key.strip() if key else None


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


def make_chunks(file_name, pages):
    chunks = []
    for page_no, text in pages:
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"file": file_name, "page": page_no, "text": piece})
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def search(query, top_k, selected):
    query_vector = embed([query])[0]
    scores = st.session_state.vectors @ query_vector
    chunks = st.session_state.chunks
    ranked = [i for i in np.argsort(scores)[::-1]
              if selected == "All files" or chunks[i]["file"] == selected]

    # Give every file a share first, so one big PDF cannot hide the others
    files = {chunks[i]["file"] for i in ranked}
    share = max(1, top_k // max(1, len(files)))
    best = []
    for name in files:
        best += [i for i in ranked if chunks[i]["file"] == name][:share]
    best += [i for i in ranked if i not in best][:max(0, top_k - len(best))]
    best.sort(key=lambda i: scores[i], reverse=True)
    return [{**st.session_state.chunks[i], "score": float(scores[i])} for i in best]


def stream_llm(question, context_chunks, history, api_key, file_names):
    context = "\n\n".join(
        f"[{c['file']}, Page {c['page']}] {c['text']}" for c in context_chunks
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You answer questions using ONLY the context taken from PDF files. "
                "Use the earlier chat only to understand follow-up questions. "
                "If the answer is not in the context, say you could not find it "
                "in the documents. Mention file names and page numbers when useful. "
                f"The uploaded files are: {', '.join(file_names)}."
            ),
        }
    ]
    for m in history[-HISTORY_MESSAGES:]:
        messages.append({"role": m["role"], "content": m["content"]})
    messages.append(
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}
    )

    client = Groq(api_key=api_key)
    stream = client.chat.completions.create(
        model=MODEL_NAME, messages=messages, temperature=0.2, stream=True
    )
    for part in stream:
        if part.choices and part.choices[0].delta.content:
            yield part.choices[0].delta.content


def show_sources(sources):
    with st.expander("Sources used"):
        for c in sources:
            st.markdown(f"**{c['file']}, page {c['page']}** (match: {c['score']:.2f})")
            st.text(c["text"][:300] + "...")


# ---------- App ----------
api_key = get_api_key()
if not api_key:
    st.error("GROQ_API_KEY not found. Add it to .streamlit/secrets.toml (local) "
             "or to the Secrets box on Streamlit Cloud.")
    st.stop()

uploaded = st.sidebar.file_uploader(
    "Upload PDFs", type="pdf", accept_multiple_files=True
)
top_k = st.sidebar.slider("Chunks to use per answer", 2, 8, TOP_K)

if not uploaded:
    st.info("Upload one or more PDFs from the sidebar to begin.")
    st.stop()

doc_id = tuple((f.name, f.size) for f in uploaded)
if st.session_state.get("doc_id") != doc_id:
    with st.spinner("Reading and indexing your PDFs..."):
        chunks = []
        for file in uploaded:
            try:
                new_chunks = make_chunks(file.name, read_pdf(file))
            except Exception as e:
                st.warning(f"Could not read {file.name}: {e}")
                continue
            if not new_chunks:
                st.warning(f"No text found in {file.name}. It may be a scanned PDF.")
            chunks.extend(new_chunks)
        if not chunks:
            st.error("No readable text in the uploaded files.")
            st.stop()
        st.session_state.chunks = chunks
        st.session_state.vectors = embed(
            [f"{c['file']}\n{c['text']}" for c in chunks]
        )
        st.session_state.doc_id = doc_id
        st.session_state.history = []

st.sidebar.success(f"Indexed {len(st.session_state.chunks)} chunks.")

file_names = [f.name for f in uploaded]
for name in file_names:
    count = sum(c["file"] == name for c in st.session_state.chunks)
    note = "" if count else " (no text found, maybe scanned)"
    st.sidebar.write(f"{name}: {count} chunks{note}")
selected = st.sidebar.selectbox("Search in", ["All files"] + file_names)

if st.sidebar.button("Clear chat"):
    st.session_state.history = []

history = st.session_state.history

for message in history:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

question = st.chat_input("Ask something about your PDFs")
if question:
    with st.chat_message("user"):
        st.write(question)

    # Include the previous question so follow-ups like "explain it more" still search well
    previous = [m["content"] for m in history if m["role"] == "user"][-1:]
    found = search(" ".join(previous + [question]), top_k, selected)
    if not found:
        st.warning("This file has no readable text.")
        st.stop()

    with st.chat_message("assistant"):
        try:
            reply = st.write_stream(stream_llm(question, found, history, api_key, file_names))
        except groq.APIConnectionError:
            st.error("Could not connect to Groq. Check your internet and try again.")
        except groq.AuthenticationError:
            st.error("Invalid API key. Check GROQ_API_KEY.")
        except groq.RateLimitError:
            st.error("Rate limit reached. Wait a little and try again.")
        except groq.APIError as e:
            st.error(f"Groq error: {e}")
        else:
            show_sources(found)
            history.append({"role": "user", "content": question})
            history.append({"role": "assistant", "content": reply, "sources": found})

if history:
    chat_text = "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in history)
    st.sidebar.download_button("Download chat", chat_text, file_name="chat.txt")
