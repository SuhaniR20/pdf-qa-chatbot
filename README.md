# PDF Q&A Chatbot (RAG)

Upload text-based PDFs and ask questions about them. The LLM is instructed to answer only from your documents, and the source pages are shown.

**Live demo:** <https://pdf-app-chatbot.streamlit.app/>

## How it works
1. **Extract** text from each PDF page by page (pypdf).
2. **Chunk** the text into overlapping pieces of up to 800 characters, ending at a space where possible.
3. **Embed** each chunk into a vector (FastEmbed, BAAI/bge-small-en-v1.5).
4. **Rewrite** follow-up questions into complete questions using the recent chat.
5. **Retrieve** the most similar chunks (4 by default, adjustable from 2 to 8) using cosine similarity with NumPy.
6. **Generate** the answer with an LLM (Groq API), using the retrieved chunks as context.

## Features
- Upload multiple PDFs and search all or one of them
- Follow-up questions are rewritten before searching
- Streaming answers with file names and page numbers
- Friendly messages for connection, API key and rate limit errors
- Download or clear the chat

## Tech stack
Python, Streamlit, pypdf, FastEmbed, NumPy, Groq API

## Project structure
- `app.py`: user interface and LLM calls
- `rag.py`: PDF reading, chunking and search

## Run locally
```bash
pip install -r requirements.txt
```
Create `.streamlit/secrets.toml`:
```toml
GROQ_API_KEY = "your_key_here"
```
Then run:
```bash
python -m streamlit run app.py
```

## Limitations
- Scanned PDFs (images without text) are not supported.
- The search index is rebuilt for each new session.

## Ideas for improvement
- Use a vector database such as FAISS or Chroma
- Re-rank the retrieved chunks
- Add OCR for scanned PDFs
