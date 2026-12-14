"""PDF reading, chunking and search. Used by app.py and evaluate.py."""
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding
from pypdf import PdfReader

CHUNK_SIZE = 800      # maximum characters per chunk
CHUNK_OVERLAP = 150   # characters shared between neighbouring chunks


@lru_cache(maxsize=1)
def load_embedder():
    # Small, free embedding model that runs on CPU (downloaded on first run)
    return TextEmbedding("BAAI/bge-small-en-v1.5")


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


def make_chunks(file_name, pages, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    for page_no, text in pages:
        text = " ".join(text.split())  # turn line breaks and extra spaces into one space
        start = 0
        while start < len(text):
            end = start + size
            if end < len(text):
                space = text.rfind(" ", start, end + 1)
                if space > start + overlap:
                    end = space        # end the chunk at a space
            piece = text[start:end].strip()
            if piece:
                chunks.append({"file": file_name, "page": page_no, "text": piece})
            if end >= len(text):
                break
            next_start = end - overlap
            space = text.find(" ", next_start - 1, end)
            start = space + 1 if space != -1 else next_start  # begin at a whole word
    return chunks


def build_vectors(chunks):
    return embed([f"{c['file']}\n{c['text']}" for c in chunks])


def search(query, chunks, vectors, top_k, selected="All files"):
    scores = vectors @ embed([query])[0]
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
    best = best[:top_k]  # never return more than the slider value
    return [{**chunks[i], "score": float(scores[i])} for i in best]
