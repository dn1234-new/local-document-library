"""One writer per index, across processes (multi-user phase 2d).

Several server instances (and the indexing worker, src/indexer.py) can open the same collection.
Opening reads new or changed files and writes them into that collection's store (src/ingest.py),
so two processes doing it at once could add the same file twice. index_lock(name) lets one in at
a time; the others wait, then find the store up to date and only read it.

With Valkey (RAG_VALKEY_URL) the lock lives there, so it works across machines too: a key set
with "only if absent" and an expiry, renewed while held, and removed only by its holder (a lock
that outlives a crashed holder expires by itself). Without Valkey it is a file lock (fcntl) in
index_store/locks/, which works between processes on one machine.
"""
import contextlib
import fcntl
import os
import secrets
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK_DIR = ROOT / "index_store" / "locks"
TTL_MS = 120_000          # a held Valkey lock is renewed every TTL/3
WAIT_SECONDS = 3600       # give up waiting after this long (an hour: a very large book)

_RELEASE = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end"
_RENEW = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('pexpire', KEYS[1], ARGV[2]) else return 0 end"


class LockTimeout(Exception):
    pass


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:120] or "default"


@contextlib.contextmanager
def _valkey_lock(client, name: str, wait: float):
    key, token = f"ldl:lock:{_safe(name)}", secrets.token_hex(16)
    deadline = time.time() + wait
    while not client.set(key, token, nx=True, px=TTL_MS):
        if time.time() > deadline:
            raise LockTimeout(f"index {name} is still being written by another process")
        time.sleep(0.2)
    stop = threading.Event()

    def renew():
        while not stop.wait(TTL_MS / 3000):
            try:
                client.eval(_RENEW, 1, key, token, TTL_MS)
            except Exception:
                pass

    t = threading.Thread(target=renew, daemon=True, name=f"lock-{name}")
    t.start()
    try:
        yield
    finally:
        stop.set()
        try:
            client.eval(_RELEASE, 1, key, token)
        except Exception:
            pass   # it expires by itself


@contextlib.contextmanager
def _file_lock(name: str, wait: float):
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK_DIR / f"{_safe(name)}.lock", os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.time() + wait
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.time() > deadline:
                    raise LockTimeout(f"index {name} is still being written by another process")
                time.sleep(0.2)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def index_lock(name: str, wait: float = WAIT_SECONDS):
    """with index_lock(store name): ...  Exclusive across processes (and threads)."""
    import cache
    if cache.kind() == "valkey":
        return _valkey_lock(cache.client(), name, wait)
    return _file_lock(name, wait)
