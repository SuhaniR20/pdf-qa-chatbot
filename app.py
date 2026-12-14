import os

import groq
import streamlit as st
from groq import Groq

from rag import build_vectors, make_chunks, read_pdf, search

# ---------- Settings ----------
# If Groq changes/removes this model, pick a current one from console.groq.com
# and either edit this line or set the GROQ_MODEL environment variable.
MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
TOP_K = 4             # default number of chunks sent to the LLM
HISTORY_MESSAGES = 6  # recent chat messages sent to the LLM for follow-ups

st.set_page_config(page_title="PDF Q&A Chatbot", page_icon="📄")
st.title("📄 PDF Q&A Chatbot (RAG)")
st.caption("Upload PDFs and ask questions. Answers come from your documents.")


# ---------- Helpers ----------
def get_api_key():
    try:
        key = st.secrets["GROQ_API_KEY"]
    except Exception:
        key = os.getenv("GROQ_API_KEY")
    # A stray space or newline in the key can break the request
    return key.strip() if key else None


def rewrite_question(question, history, api_key):
    """Turn a follow-up like "explain it more" into a complete search question."""
    if not history:
        return question
    recent = "\n".join(
        f"{m['role']}: {m['content'][:500]}" for m in history[-HISTORY_MESSAGES:]
    )
    prompt = (
        "Rewrite the last question so it makes sense without the chat. "
        "If it starts a new topic, return it unchanged. "
        "Reply with the question only.\n\n"
        f"Chat:\n{recent}\n\nLast question: {question}"
    )
    try:
        reply = Groq(api_key=api_key).chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return (reply.choices[0].message.content or "").strip() or question
    except groq.APIError:
        # If rewriting fails, fall back to previous question + new question
        previous = [m["content"] for m in history if m["role"] == "user"][-1:]
        return " ".join(previous + [question])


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
        st.session_state.vectors = build_vectors(chunks)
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

    search_query = rewrite_question(question, history, api_key)
    found = search(search_query, st.session_state.chunks,
                   st.session_state.vectors, top_k, selected)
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
