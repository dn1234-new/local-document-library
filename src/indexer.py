"""The indexing worker (multi-user phase 2d): reads new documents in the background.

    RAG_MULTIUSER=1 RAG_VALKEY_URL=valkey://localhost:6379/0 python src/indexer.py

When a file is uploaded, the server that took it puts a job on a Valkey list (tenancy.INDEX_QUEUE)
and answers at once. This worker takes jobs one by one, reads the new files and embeds them into
that folder's store, under the same per-store lock the servers use (src/locks.py). The next question
then finds the store ready and only loads it. Run one or more; each job is taken by exactly one.
Without Valkey there is no worker: each server indexes in a background thread instead.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cache  # noqa: E402
import tenancy  # noqa: E402


def allowed(folder: Path) -> bool:
    """Only folders inside the library (a job is a path; never index anything else)."""
    try:
        folder.resolve().relative_to(tenancy.LIBRARY_DIR.resolve())
        return folder.is_dir()
    except ValueError:
        return False


def run_once(client, timeout: int = 5) -> str | None:
    """Take one job (waiting up to timeout seconds) and do it. Returns the folder, or None."""
    job = client.blpop([tenancy.INDEX_QUEUE], timeout=timeout)
    if not job:
        return None
    raw = job[1].decode() if isinstance(job[1], bytes) else job[1]
    folder = Path(raw)
    if not allowed(folder):
        print(f"[indexer] ignored a job outside the library: {raw}", file=sys.stderr, flush=True)
        return None
    t = time.time()
    try:
        tenancy.index_now(folder)
        print(f"[indexer] {folder.name}: done in {time.time() - t:.1f} s", file=sys.stderr, flush=True)
    except Exception as err:
        print(f"[indexer] {folder.name} failed: {type(err).__name__}: {err}", file=sys.stderr, flush=True)
    return str(folder)


def main() -> None:
    if cache.kind() != "valkey":
        raise SystemExit("The indexing worker needs Valkey: set RAG_VALKEY_URL (and pip install valkey).")
    import valkey
    # a socket timeout longer than the wait for a job (without it, a 5 s wait failed with a read timeout in testing)
    client = valkey.Valkey.from_url(cache.VALKEY_URL, socket_timeout=30)
    print(f"[indexer] waiting for jobs on {tenancy.INDEX_QUEUE}", file=sys.stderr, flush=True)
    while True:
        try:
            run_once(client)
        except KeyboardInterrupt:
            break
        except Exception as err:   # Valkey restarting, say: wait and go on
            print(f"[indexer] {type(err).__name__}: {err}", file=sys.stderr, flush=True)
            time.sleep(2)


if __name__ == "__main__":
    main()
