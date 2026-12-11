# PDF Q&A Chatbot (RAG)

Upload any text-based PDF and ask questions about it. Answers are generated only from the document, with the source pages shown.

**Live demo:** <https://pdf-app-chatbot.streamlit.app/>

## How it works
1. **Extract** text from the PDF page by page (pypdf).
2. **Chunk** the text into overlapping pieces of about 800 characters.
3. **Embed** each chunk into a vector (fastembed, BAAI/bge-small-en-v1.5).
4. **Retrieve** the 4 chunks most similar to the question (cosine similarity with NumPy).
5. **Generate** the answer with an LLM (Groq API), using only the retrieved chunks as context.

## Tech stack
Python, Streamlit, pypdf, fastembed, NumPy, Groq API

## Run locally
```
pip install -r requirements.txt
```
Create `.streamlit/secrets.toml`:
```
GROQ_API_KEY = "your_key_here"
```
Then:
```
streamlit run app.py
```

## Features
- Upload multiple PDFs and search all or one of them
- Follow-up questions using recent chat history
- Streaming answers with file name and page sources
- Friendly messages for connection, API key and rate limit errors
- Download or clear chat

## Limitations
- Scanned PDFs (images without text) are not supported.
- multiple pdf at a time.

## Ideas for improvement
- Support multiple PDFs
- Use a vector database such as FAISS or Chroma
- Re-ranking of retrieved chunks
