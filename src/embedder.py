"""Step 3: turn chunks into vectors with an Ollama embedding model."""
import numpy as np
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

from config import EMBED_MODEL, EMBED_NUM_CTX, KEEP_ALIVE, OLLAMA_URL, prefixes_for


def get_embedder() -> OllamaEmbeddings:
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_URL, keep_alive=KEEP_ALIVE,
                            num_ctx=EMBED_NUM_CTX)


def embed_chunks(chunks: list[Document], batch_size: int = 32) -> np.ndarray:
    """Return an (n_chunks, dim) float32 array, one row per chunk, in order."""
    embedder = get_embedder()
    prefix = prefixes_for(EMBED_MODEL)["document"]
    texts = [prefix + c.page_content for c in chunks]

    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(embedder.embed_documents(texts[start:start + batch_size]))
    return np.asarray(vectors, dtype=np.float32)


def embed_query(question: str) -> np.ndarray:
    """Embed a single question using the query prefix for the model."""
    embedder = get_embedder()
    text = prefixes_for(EMBED_MODEL)["query"] + question
    return np.asarray(embedder.embed_query(text), dtype=np.float32)


def embed_texts(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed already-prepared document texts (prefix added by the caller)."""
    embedder = get_embedder()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        vectors.extend(embedder.embed_documents(texts[start:start + batch_size]))
    return np.asarray(vectors, dtype=np.float32)
