"""Step 4: search the saved vectors for the chunks most similar to a question."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def index_dir(model: str) -> Path:
    return ROOT / "tests" / "index_cache" / model.replace(":", "_")


def load_index(model: str) -> tuple[np.ndarray, np.ndarray]:
    """Load vectors and chunk IDs saved by test_embedding.py."""
    path = index_dir(model) / "vectors.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"No index for {model} at {path}. Run tests/test_embedding.py first.")
    data = np.load(path, allow_pickle=False)
    vectors = data["vectors"].astype(np.float32)
    # Normalise so that a dot product equals cosine similarity.
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors, data["ids"]


def search(query_vec: np.ndarray, vectors: np.ndarray, k: int = 5) -> np.ndarray:
    """Return the indices of the top-k chunks, best first."""
    q = query_vec / np.linalg.norm(query_vec)
    scores = vectors @ q
    k = min(k, len(scores))
    top = np.argpartition(-scores, k - 1)[:k]
    return top[np.argsort(-scores[top])]
