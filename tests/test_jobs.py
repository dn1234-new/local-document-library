"""Offline checks for background jobs (src/jobs.py) and the chat server's non-blocking replies:
progress lines while a long reply runs, the same question in the same chat getting the running or
finished job instead of a second run, and clients that do not stream being told to ask again.
No Ollama needed.   python tests/test_jobs.py
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RAG_TRACE", "0")
os.environ["RAG_WARMUP"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jobs  # noqa: E402

failed = 0


def check(name, ok, detail=""):
    global failed
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if not ok and detail else ""))
    failed += not ok


def wait_done(key, limit=10):
    t = time.time()
    while time.time() - t < limit:
        j = jobs.get(key)
        if j and j["status"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    return jobs.get(key)


print("jobs")
text_of = lambda m: m.get("content", "")   # noqa: E731
k1 = jobs.job_key("u1", None, [{"role": "user", "content": "q"}], text_of)
check("the same user messages make the same key, replies ignored", k1 == jobs.job_key(
    "u1", None, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "x"}][:1], text_of)
      and k1 != jobs.job_key("u2", None, [{"role": "user", "content": "q"}], text_of))


def slow():
    jobs.report("step one")
    time.sleep(0.4)
    return "the answer", {"status": "answered"}


j = jobs.start(k1, slow)
time.sleep(0.15)
running = jobs.find(k1)
check("a running job is found, with its progress", running and running["status"] == "running"
      and running["progress"] == "step one", running)
done = wait_done(k1)
check("its result is kept", done["status"] == "done" and done["text"] == "the answer")
check("a finished job answers again for a while", jobs.find(k1) is not None)
saved = jobs.REUSE
jobs.REUSE = 0
check("... then the question is answered afresh", jobs.find(k1) is None)
jobs.REUSE = saved
k2 = jobs.job_key("u1", None, [{"role": "user", "content": "boom"}], text_of)
jobs.start(k2, lambda: 1 / 0)
bad = wait_done(k2)
check("a failing job says what went wrong and is not reused", bad["status"] == "failed"
      and "ZeroDivisionError" in bad["text"] and jobs.find(k2) is None)
k3 = "stale-job"
jobs._save({"key": k3, "id": "x", "status": "running", "beat": time.time() - 999, "progress": ""})
check("a running job whose process stopped is treated as gone", jobs.get(k3)["status"] == "gone" and jobs.find(k3) is None)

print("chat server")
try:
    from starlette.testclient import TestClient
except Exception as err:   # httpx missing
    TestClient = None
    print(f"SKIP  HTTP checks: {err}")
if TestClient:
    import server
    calls = []

    def fake_respond(messages, collection=None, user=None):
        calls.append(messages[-1]["content"])
        if "slow" in messages[-1]["content"]:
            jobs.report("writing the summary")
            time.sleep(2.5)
        return f"Answer to {messages[-1]['content']}.", {"status": "answered", "tokens": 0}

    server.respond = fake_respond
    server.get_library = lambda: None          # no documents or models needed here
    server.start_watcher = lambda: None
    server.FIRST_PROGRESS, server.PROGRESS_EVERY, server.NONSTREAM_WAIT = 0.5, 1, 1
    server.API_KEY = ""
    with TestClient(server.app, base_url="http://127.0.0.1:8000") as http:
        body = {"model": "document-search", "stream": True, "messages": [{"role": "user", "content": "slow summary"}]}
        r = http.post("/v1/chat/completions", json=body)
        text = r.text
        check("a long reply streams progress lines, then the answer", "Still working" in text
              and "writing the summary" in text and "Answer to slow summary." in text, text[:400])
        check("... and the first line says the chat can be closed", "You can close this chat" in text)
        r = http.post("/v1/chat/completions", json=body)
        check("asked again in the same chat: the finished job, no second run",
              calls.count("slow summary") == 1 and "Answer to slow summary." in r.text and "From saved answers" in r.text,
              (calls, r.text[-200:]))
        body2 = {"model": "document-search", "messages": [{"role": "user", "content": "slow research"}]}
        r = http.post("/v1/chat/completions", json=body2).json()["choices"][0]["message"]["content"]
        check("a client that does not stream is told to ask again", "Still working" in r and "Ask the same question" in r, r)
        time.sleep(2.5)
        r = http.post("/v1/chat/completions", json=body2).json()["choices"][0]["message"]["content"]
        check("... and then gets the result, without a second run", "Answer to slow research." in r
              and calls.count("slow research") == 1, (calls, r))
        r = http.post("/v1/chat/completions", json={"model": "document-search", "messages": [
            {"role": "user", "content": "quick"}]}).json()["choices"][0]["message"]["content"]
        check("a quick reply has no progress line", r.startswith("Answer to quick.") and "Still working" not in r, r)
        check("the turn in the queue was given back after each job", server._queue.busy == 0, server._queue.busy)

print("\nall passed" if not failed else f"\n{failed} FAILED")
sys.exit(1 if failed else 0)
