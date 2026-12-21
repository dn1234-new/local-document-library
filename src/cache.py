"""The shared layer for multi-user mode: rate limits and the exact-repeat answer cache.

With RAG_VALKEY_URL (for example valkey://localhost:6379/0 or redis://localhost:6379/0) it uses
Valkey, so several server instances share the same counters and cache (`pip install valkey`, the
MIT-licensed client). Without it, or when Valkey cannot be reached, it uses this process's memory:
everything still works, only nothing is shared between instances. Losing the cache never loses data.

Answer cache rules (the design review, "Scaling and caching"):
  - The key is the question (after follow-up condensing, so it stands on its own), the collection
    asked for, and a version that changes when the documents or the models change. Old entries are
    simply never asked for again, and expire after RAG_ANSWER_CACHE_SECONDS.
  - Users without private documents share one cache (their library is exactly the common library).
  - A user with private documents has entries of their own, keyed by their user key and the version
    of their files: never shared, never read by anyone else.
  - Only answered questions are kept (not "not found", errors or clarifying questions).
RAG_ANSWER_CACHE_SECONDS=0 turns the answer cache off. RAG_USER_RATE is questions per user per minute.
"""
import hashlib
import json
import os
import re
import sys
import threading
import time

VALKEY_URL = os.environ.get("RAG_VALKEY_URL", "").strip()
ANSWER_SECONDS = int(os.environ.get("RAG_ANSWER_CACHE_SECONDS", "86400"))
USER_RATE = int(os.environ.get("RAG_USER_RATE", "20"))
PREFIX = "ldl:"


class _Memory:
    """The few Valkey commands used here, in this process's memory."""

    def __init__(self):
        self._data: dict[str, tuple[float, object]] = {}
        self._lock = threading.Lock()

    def _live(self, key):
        item = self._data.get(key)
        if item and item[0] and item[0] < time.time():
            del self._data[key]
            return None
        return item

    def get(self, key):
        with self._lock:
            item = self._live(key)
            return item[1] if item else None

    def set(self, key, value, ex=None):
        with self._lock:
            self._data[key] = (time.time() + ex if ex else 0, value)
            if len(self._data) > 50_000:   # a bound, not an LRU: drop the oldest-inserted tenth
                for k in list(self._data)[:5_000]:
                    del self._data[k]

    def incr(self, key):
        with self._lock:
            item = self._live(key)
            n = int(item[1]) + 1 if item else 1
            self._data[key] = (item[0] if item else 0, n)
            return n

    def delete(self, key):
        with self._lock:
            self._data.pop(key, None)

    def expire(self, key, seconds):
        with self._lock:
            item = self._live(key)
            if item:
                self._data[key] = (time.time() + seconds, item[1])


_client = None
_kind = "memory"


def client():
    """Valkey if configured and reachable, else memory. Chosen once per process."""
    global _client, _kind
    if _client is None:
        if VALKEY_URL:
            try:
                import valkey
                c = valkey.Valkey.from_url(VALKEY_URL, socket_timeout=1, socket_connect_timeout=1)
                c.ping()
                _client, _kind = c, "valkey"
                print(f"[cache] using Valkey at {VALKEY_URL.split('@')[-1]}", file=sys.stderr, flush=True)
            except Exception as err:   # not installed, not running: work without it
                print(f"[cache] Valkey not usable ({type(err).__name__}: {err}); using memory",
                      file=sys.stderr, flush=True)
        if _client is None:
            _client, _kind = _Memory(), "memory"
    return _client


def kind() -> str:
    client()
    return _kind


def _safe(call, default=None):
    """A cache failure must never fail a question."""
    try:
        return call()
    except Exception as err:
        print(f"[cache] {type(err).__name__}: {err}", file=sys.stderr, flush=True)
        return default


# ---------- rate limit ----------

def allow(user_key: str, limit: int | None = None) -> bool:
    """True if this user may ask another question this minute (fixed one-minute windows)."""
    limit = USER_RATE if limit is None else limit
    if limit <= 0:
        return True
    key = f"{PREFIX}rate:{user_key}:{int(time.time() // 60)}"
    c = client()
    n = _safe(lambda: c.incr(key), 1)
    if n == 1:
        _safe(lambda: c.expire(key, 120))
    return n <= limit


# ---------- answer cache ----------

FILLER = re.compile(r"^(?:(?:hi|hey|hello|ok|okay|so|please|kindly)\b[\s,]*|(?:can|could|would|will)\s+you\s+(?:please\s+)?"
                    r"(?:tell\s+me\s+)?|tell\s+me\s+)+|[\s,]*\b(?:please|thanks|thank\s+you)\s*$", re.I)


def same_question(question: str) -> str:
    """The question as the answer cache compares it: case, punctuation, a polite opening or ending,
    and British -ise spellings do not make a different question ("Summarise ...!" = "summarize ...").
    Numbers, $ and % are kept: they change the answer."""
    q = question.lower().replace("’", "'")
    q = re.sub(r"(?<=\w)is(e|es|ed|ing|ation|ations)\b", r"iz\1", q)
    q = re.sub(r"[^\w\s$%.]|(?<!\d)\.|\.(?!\d)", " ", q)
    q = " ".join(q.split())
    return FILLER.sub("", q).strip() or q


def answer_key(question: str, collection: str | None, common_version: str,
               user_key: str | None = None, private_version: str | None = None) -> str:
    """Shared key when private_version is None (the user has no private documents), else the user's own."""
    q = same_question(question)
    scope = "common" if private_version is None else f"user:{user_key}:{private_version}"
    raw = json.dumps([q, collection or "", common_version, scope])
    own = "" if private_version is None else f"user:{user_key}:"   # so forget_user can find them
    return f"{PREFIX}answer:{own}{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"


def forget_user(user_key: str) -> int:
    """Delete the cached answers made from this user's own documents. Returns how many."""
    c = client()
    pattern = f"{PREFIX}answer:user:{user_key}:"
    if isinstance(c, _Memory):
        with c._lock:
            gone = [k for k in c._data if k.startswith(pattern)]
            for k in gone:
                del c._data[k]
        return len(gone)
    gone = list(_safe(lambda: list(c.scan_iter(match=pattern + "*", count=500))) or [])
    if gone:
        _safe(lambda: c.delete(*gone))
    return len(gone)


def get_answer(key: str) -> dict | None:
    if ANSWER_SECONDS <= 0:
        return None
    c = client()
    raw = _safe(lambda: c.get(key))
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def put_answer(key: str, value: dict) -> None:
    if ANSWER_SECONDS <= 0:
        return
    c = client()
    _safe(lambda: c.set(key, json.dumps(value, ensure_ascii=False), ex=ANSWER_SECONDS))


# ---------- quotes kept for "evidence" ----------
# An answer shows its pages; its quotes are kept here for a day and shown when the user replies
# "evidence". They are found by the end of the answer's own text (the reply as the chat sends it
# back), under the user's key, so forget_user deletes them with the user's cached answers.

EVIDENCE_SECONDS = 86400


def _evidence_key(scope: str, reply: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "", reply.lower())
    return f"{PREFIX}answer:user:{scope}:ev:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


def put_evidence(scope: str, reply: str, evidence: str) -> None:
    c = client()
    _safe(lambda: c.set(_evidence_key(scope, reply), evidence, ex=EVIDENCE_SECONDS))


def get_evidence(scope: str, reply: str) -> str | None:
    """The reply as the chat sends it back can start with notes the answer did not have
    ("Searching for: ..."), so it is tried from each of its first few paragraphs."""
    c = client()
    paras = re.split(r"\n\s*\n", reply.strip())
    for i in range(min(len(paras), 6)):
        raw = _safe(lambda: c.get(_evidence_key(scope, "\n\n".join(paras[i:]))))
        if raw is not None:
            return raw.decode("utf-8") if isinstance(raw, bytes) else raw
    return None
