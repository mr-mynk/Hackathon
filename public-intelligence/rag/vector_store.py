"""
FAISS-backed vector store for RAG.

Workflow:
  1. Load markdown docs from data/knowledge/
  2. Chunk into ~500-token passages
  3. Embed with OpenAI text-embedding-3-small
  4. Store in FAISS index on disk

At query time, embed the question and return top-k similar chunks.
"""

import json
import os
import numpy as np
import faiss
from pathlib import Path
from openai import OpenAI

from config import (
    OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL, LLM_BASE_URL,
    EMBEDDING_DIMENSION, KNOWLEDGE_DIR, VECTOR_STORE_DIR,
)


_client: OpenAI | None = None


def _get_openai():
    global _client
    if _client is None and OPENAI_API_KEY and OPENAI_EMBEDDING_MODEL:
        _client = OpenAI(api_key=OPENAI_API_KEY, base_url=LLM_BASE_URL)
    return _client


# ── Chunking ────────────────────────────────────────────

def _load_documents() -> list[dict]:
    """Read all .md files from the knowledge directory."""
    docs = []
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": path.stem, "text": text})
    return docs


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks by character count (rough token proxy)."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


def _chunk_documents(docs: list[dict]) -> list[dict]:
    """Chunk all documents, preserving source metadata."""
    chunks = []
    for doc in docs:
        for chunk_text in _chunk_text(doc["text"]):
            chunks.append({"source": doc["source"], "text": chunk_text})
    return chunks


# ── Embedding ───────────────────────────────────────────

def _fallback_embeddings(texts: list[str]) -> np.ndarray:
    """TF-IDF + SVD fallback — works offline without any API key."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD

    dim = min(EMBEDDING_DIMENSION, len(texts) - 1, 500)
    vectorizer = TfidfVectorizer(max_features=5000)
    tfidf = vectorizer.fit_transform(texts)
    svd = TruncatedSVD(n_components=max(dim, 2), random_state=42)
    dense = svd.fit_transform(tfidf)

    # Pad to EMBEDDING_DIMENSION so FAISS index shape is consistent
    if dense.shape[1] < EMBEDDING_DIMENSION:
        padding = np.zeros((dense.shape[0], EMBEDDING_DIMENSION - dense.shape[1]), dtype="float32")
        dense = np.hstack([dense, padding])
    return dense.astype("float32")


def _embed_texts(texts: list[str]) -> np.ndarray:
    """Batch-embed via OpenAI. Falls back to TF-IDF/SVD if unavailable."""
    client = _get_openai()
    if client is None:
        print("No OpenAI API key — using TF-IDF/SVD fallback embeddings.")
        return _fallback_embeddings(texts)

    try:
        response = client.embeddings.create(model=OPENAI_EMBEDDING_MODEL, input=texts)
        return np.array([d.embedding for d in response.data], dtype="float32")
    except Exception as e:
        print(f"OpenAI embedding failed ({e}) — using TF-IDF/SVD fallback.")
        return _fallback_embeddings(texts)


# ── Index management ────────────────────────────────────

INDEX_FILE = VECTOR_STORE_DIR / "faiss.index"
META_FILE = VECTOR_STORE_DIR / "chunks.json"


def build_index() -> int:
    """Build (or rebuild) the FAISS index from knowledge documents."""
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    docs = _load_documents()
    if not docs:
        return 0

    chunks = _chunk_documents(docs)
    texts = [c["text"] for c in chunks]

    embeddings = _embed_texts(texts)

    # L2 flat index — exact search, fine for <10k vectors
    index = faiss.IndexFlatL2(EMBEDDING_DIMENSION)
    index.add(embeddings)

    faiss.write_index(index, str(INDEX_FILE))
    META_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=2))

    return len(chunks)


def load_index() -> tuple[faiss.Index | None, list[dict]]:
    """Load persisted index + metadata. Returns (None, []) if not built."""
    if not INDEX_FILE.exists() or not META_FILE.exists():
        return None, []
    index = faiss.read_index(str(INDEX_FILE))
    chunks = json.loads(META_FILE.read_text())
    return index, chunks


# ── Retrieval ───────────────────────────────────────────

def retrieve(query: str, top_k: int = 5) -> list[dict]:
    """
    Embed the query and return the top-k most relevant knowledge chunks.
    Each result includes source, text, and similarity score.
    """
    index, chunks = load_index()
    if index is None:
        return []

    query_vec = _embed_texts([query])
    distances, indices = index.search(query_vec, min(top_k, len(chunks)))

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < 0:
            continue
        chunk = chunks[idx]
        results.append({
            "source": chunk["source"],
            "text": chunk["text"],
            "score": round(float(dist), 4),
        })
    return results
