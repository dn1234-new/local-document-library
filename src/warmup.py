"""Load the embedding and chat models into Ollama before the first question (keep-alive, #9).

    python src/warmup.py      # before a command-line session; prints how long each load took

The chat and MCP servers call start_background() when they start, so the first real question
does not wait for the models to load. Afterwards config.KEEP_ALIVE keeps them loaded.
RAG_WARMUP=0 turns the server warm-up off. A failure (Ollama not running) is only reported.
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CHAT_MODEL, CHAT_NUM_CTX, EMBED_MODEL, GRADE_MODEL, KEEP_ALIVE, OLLAMA_URL,  # noqa: E402
                    SELF_CORRECT, WARMUP)


def warm(quiet: bool = False) -> dict:
    """One tiny embedding and a one-token chat reply. Returns {model: seconds or error text}.
    Not traced and not counted in the token meter: it is not a user question."""
    out = {}
    try:
        from embedder import get_embedder
        t = time.perf_counter()
        get_embedder().embed_query("warm up")
        out[EMBED_MODEL] = round(time.perf_counter() - t, 2)
    except Exception as exc:   # noqa: BLE001
        out[EMBED_MODEL] = f"failed: {type(exc).__name__}: {exc}"
    try:
        from langchain_ollama import ChatOllama
        t = time.perf_counter()
        ChatOllama(model=CHAT_MODEL, base_url=OLLAMA_URL, temperature=0, num_predict=1,
                   keep_alive=KEEP_ALIVE, num_ctx=CHAT_NUM_CTX).invoke("Reply with OK.")
        out[CHAT_MODEL] = round(time.perf_counter() - t, 2)
    except Exception as exc:   # noqa: BLE001
        out[CHAT_MODEL] = f"failed: {type(exc).__name__}: {exc}"
    if SELF_CORRECT and GRADE_MODEL and GRADE_MODEL != CHAT_MODEL:   # the support checker (src/selfcheck.py)
        try:
            t = time.perf_counter()
            ChatOllama(model=GRADE_MODEL, base_url=OLLAMA_URL, temperature=0, num_predict=1,
                       keep_alive=KEEP_ALIVE, num_ctx=CHAT_NUM_CTX).invoke("Document: warm up\nClaim: warm up")
            out[GRADE_MODEL] = round(time.perf_counter() - t, 2)
        except Exception as exc:   # noqa: BLE001
            out[GRADE_MODEL] = f"failed: {type(exc).__name__}: {exc}"
    if not quiet:
        for model, r in out.items():
            print(f"[warmup] {model}: " + (f"loaded in {r} s" if isinstance(r, float) else r)
                  + (f", kept for {KEEP_ALIVE} s after last use" if isinstance(r, float) else ""),
                  file=sys.stderr, flush=True)
    return out


def start_background() -> threading.Thread | None:
    """Warm up in a background thread (servers). None when RAG_WARMUP=0."""
    if not WARMUP:
        return None
    th = threading.Thread(target=warm, name="warmup", daemon=True)
    th.start()
    return th


if __name__ == "__main__":
    r = warm()
    sys.exit(0 if all(isinstance(v, float) for v in r.values()) else 1)
