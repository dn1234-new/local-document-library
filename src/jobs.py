"""Background jobs: every chat reply is worked out in a job, so a long one (a chapter summary that is
not saved yet, a research run, re-reading changed documents) never ties up the connection.

  - start(key, work) runs work() in a thread and returns the job at once; find(key) returns the job
    for the same question, so asking again (in the same chat, also after closing it) gets the result,
    or the job's progress while it still runs, instead of a second run.
  - The job's state (status, progress, result) is kept in Valkey when it is in use, else in this
    process's memory, for RAG_JOB_SECONDS (default a day). A job whose process stopped sending
    heartbeats is treated as gone, and the question runs again.
  - report("writing the summary") from inside a job's thread sets its progress line; the server
    shows it in the chat while the job runs (src/server.py).

The key is the asker plus the user messages of the chat (not the replies), so the same question in
the same chat is the same job. Results are text, shown as is.
"""
import hashlib
import json
import os
import threading
import time
import uuid

import cache

JOB_SECONDS = int(os.environ.get("RAG_JOB_SECONDS", "86400"))
HEARTBEAT = 10      # seconds between "still alive" marks of a running job
STALE = 120         # a running job without a heartbeat this long is gone (its process stopped)
REUSE = 600         # a finished job answers the same question again for this long (a closed chat,
                    # a dropped connection); later the question is answered afresh (saved answers still apply)
PREFIX = cache.PREFIX   # keys are "answer:user:<owner>:job:<hash>", so cache.forget_user deletes them too
TRANSIENT = {"indexing", "queue_full", "working", "error"}   # replies that are never given again

_local = threading.local()          # the job this thread is working on (for report())
_threads: dict[str, threading.Thread] = {}


def job_key(owner: str, scope: str | None, messages: list[dict], text_of) -> str:
    users = [text_of(m).strip() for m in messages if m.get("role") == "user"]
    raw = json.dumps([owner, scope or "", users], ensure_ascii=False)
    return f"answer:user:{owner}:job:{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:32]}"


def _save(job: dict) -> None:
    c = cache.client()
    cache._safe(lambda: c.set(PREFIX + job["key"], json.dumps(job, ensure_ascii=False), ex=JOB_SECONDS))


def get(key: str) -> dict | None:
    c = cache.client()
    raw = cache._safe(lambda: c.get(PREFIX + key))
    if raw is None:
        return None
    try:
        job = json.loads(raw)
    except (TypeError, ValueError):
        return None
    if job["status"] == "running" and time.time() - job.get("beat", 0) > STALE:
        job["status"] = "gone"   # its process stopped: run it again
    return job


def find(key: str) -> dict | None:
    """The job for this key that is running or has a result (failed or gone ones are not returned)."""
    job = get(key)
    if job and job["status"] == "done" and (time.time() - job.get("finished", 0) > REUSE
                                            or (job.get("info") or {}).get("status") in TRANSIENT):
        return None   # too old, or a "still reading" kind of reply: ask afresh
    return job if job and job["status"] in ("running", "done") else None


def start(key: str, work, kind: str = "reply") -> dict:
    """Run work() -> (text, info) in a background thread. Returns the new job."""
    job = {"key": key, "id": uuid.uuid4().hex[:12], "kind": kind, "status": "running", "progress": "",
           "started": time.time(), "beat": time.time(), "text": None, "info": None}
    _save(job)

    def run():
        _local.job = job
        stop = threading.Event()

        def beat():
            while not stop.wait(HEARTBEAT):
                job["beat"] = time.time()
                _save(job)
        hb = threading.Thread(target=beat, daemon=True, name=f"job-beat-{job['id']}")
        hb.start()
        try:
            text, info = work()
            job.update(status="done", text=text, info=info)
        except Exception as err:   # noqa: BLE001  (shown to the asker, as before jobs)
            job.update(status="failed", text=f"Something went wrong while searching: {type(err).__name__}: {err}",
                       info={"status": "error", "tokens": 0})
        finally:
            stop.set()
            hb.join()
            job["finished"] = time.time()
            _save(job)
            _local.job = None
            _threads.pop(job["id"], None)
    th = threading.Thread(target=run, daemon=True, name=f"job-{job['id']}")
    _threads[job["id"]] = th
    th.start()
    return job


def report(text: str) -> None:
    """Set the progress line of the job this thread is working on (no job: nothing happens)."""
    job = getattr(_local, "job", None)
    if job is not None and job.get("progress") != text:
        job["progress"] = text
        job["beat"] = time.time()
        _save(job)


def current_progress(job: dict) -> str:
    """The job's progress line, else what a reader in this process is doing (src/progress.py)."""
    if job.get("progress"):
        return job["progress"]
    import progress
    cur = progress.CURRENT
    if cur:
        return f"{cur['what'].lower()}: {cur['done'] * 100 // max(cur['total'], 1)}% done"
    return ""
