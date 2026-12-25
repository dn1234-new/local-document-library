"""Offline checks for multi-user mode (src/tenancy.py, src/cache.py, the chat server with RAG_MULTIUSER=1).
The main question: can user A ever see user B's private documents? Every route is tried.
No Ollama: a fake embedder, a stand-in for the answer step that quotes the top passages it finds,
and temporary folders. With TEST_VALKEY_URL set, the cache is also checked against a real Valkey.
    python tests/test_multiuser.py
"""
import os
import shutil
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

tmp = Path(tempfile.mkdtemp())
os.environ.update({"RAG_MULTIUSER": "1", "RAG_LIBRARY_DIR": str(tmp / "library"), "RAG_API_KEY": "test-key",
                   "RAG_ADMINS": "admin@example.org", "RAG_USER_RATE": "5", "RAG_TRACE": "0",
                   "RAG_WARMUP": "0", "RAG_VALKEY_URL": os.environ.get("TEST_VALKEY_URL", "")})

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import embedder  # noqa: E402
import ingest  # noqa: E402
import rag  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def fake_vec(text: str, dim: int = 256) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().replace("?", " ").replace(".", " ").split():
        v[zlib.crc32(w.encode()) % dim] += 1.0
    v[0] += 0.01
    return v


embedder.embed_texts = lambda texts: [fake_vec(t) for t in texts]
rag.embed_query = fake_vec
rag.embed_texts = embedder.embed_texts
ingest.CACHE = tmp / "cache"
rag.CACHE = tmp / "cache"
ingest.STORE_DIR = tmp / "store"
rag.ask = lambda prompt, stage="chat": '{"choice": 1, "query": ""}'

calls = []


def fake_answer(index, question, extra_context=None):
    """Quote the three passages closest to the question: whatever the index can reach shows up."""
    calls.append(question)
    hits = index.retrieve(question, k=3)
    ev = [{"quote": index.chunks[i].page_content[:200], "file": index.chunks[i].metadata.get("source_file", "?")}
          for i in hits]
    return {"status": "answered", "answer": ev[0]["quote"] if ev else "", "evidence": ev}


rag.answer_question = fake_answer

import cache  # noqa: E402
import server  # noqa: E402
import skills  # noqa: E402
import tenancy  # noqa: E402

server.LOG_FILE = tmp / "logs" / "server_calls.jsonl"   # never write test calls into the real logs/
skills.LOG_FILE = tmp / "logs" / "skills.jsonl"

LIB = tmp / "library"
COMMON_TEXT = "The common handbook says the library opens at nine. Members borrow five books."
SECRET_A = "alphasecret zebra vault code is 4417"
SECRET_B = "bravosecret walrus ledger shows 9921"
(LIB / "common" / "handbook").mkdir(parents=True)
(LIB / "common" / "handbook" / "handbook.txt").write_text("\n\n".join([COMMON_TEXT] * 3), encoding="utf-8")

A = tenancy.User("user-a-id", "a@example.org")
B = tenancy.User("user-b-id", "b@example.org")
C = tenancy.User("user-c-id", "c@example.org")
ADMIN = tenancy.User("admin-id", "admin@example.org")
for u, secret in ((A, SECRET_A), (B, SECRET_B)):
    d = tenancy.user_dir(u, create=True)
    (d / "notes.txt").write_text("\n\n".join([secret] * 3), encoding="utf-8")


def ask(user, text, messages=None):
    msgs = (messages or []) + [{"role": "user", "content": text}]
    return server.respond(msgs, None, user)[0]


# ---------- users and folders ----------
print("users and folders")
check("no header, no user", tenancy.user_from_headers({}) is None)
u = tenancy.user_from_headers({"x-openwebui-user-id": "../../etc", "x-openwebui-user-email": "x@example.org"})
check("user key is a hash, never the raw id", u and u.key.isalnum() and len(u.key) == 16)
check("user folder stays under users/", tenancy.user_dir(u).parent == LIB / "users")
check("admin from RAG_ADMINS", ADMIN.is_admin and not A.is_admin)

# ---------- what each user can search ----------
print("what each user can search")
libs = tenancy.Libraries()
server._libraries = libs


def texts_of(lib):
    return " ".join(c.page_content for ix in lib.indexes.values() for c in ix.chunks)


la, lb, lc = libs.for_user(A), libs.for_user(B), libs.for_user(C)
check("A searches common and own", "handbook" in la.indexes and tenancy.PRIVATE in la.indexes)
check("A's library has no B text", "bravosecret" not in texts_of(la))
check("B's library has no A text", "alphasecret" not in texts_of(lb))
check("C (no private docs) sees common only", list(lc.indexes) == ["handbook"] and "secret" not in texts_of(lc))
check("users without private docs share one common library", libs.for_user(C) is libs._common_lib)
check("common index object shared, not copied", la.indexes["handbook"] is lb.indexes["handbook"])
check("separate stores per user", tenancy.user_dir(A).name != tenancy.user_dir(B).name)
check("all-collections search of B has no A text", "alphasecret" not in
      " ".join(c.page_content for c in lb.all_index.chunks))

# ---------- answers ----------
print("answers")
r = ask(B, "alphasecret zebra vault code")
check("B asking for A's secret gets none of it", "alphasecret" not in r and "4417" not in r, r[:200])
r = ask(A, "alphasecret zebra vault code")
check("A finds own secret", "alphasecret" in r, r[:200])
r = ask(C, "alphasecret zebra vault code")
check("C gets no private text", "secret" not in r, r[:200])
r = ask(B, "/ask-documents alphasecret zebra vault code")
check("/ask-documents as B has no A text", "alphasecret" not in r, r[:200])
r = ask(B, "list the documents")
check("document list as B shows no A files", "alphasecret" not in r and tenancy.user_dir(A).name not in r, r[:300])

# ---------- answer cache ----------
print("answer cache")
calls.clear()
ask(C, "When does the library open?")
ask(tenancy.User("user-d-id", "d@example.org"), "When does the library open?")
check("second user without private docs gets the shared cached answer", len(calls) == 1, calls)
calls.clear()
ask(A, "alphasecret zebra vault number")
r = ask(B, "alphasecret zebra vault number")
check("A's answer is never served to B from the cache", len(calls) == 2 and "alphasecret" not in r, calls)
calls.clear()
r = ask(C, "alphasecret zebra vault number")
check("nor to a user without private docs", len(calls) == 1 and "alphasecret" not in r)
k_c = cache.answer_key("q", None, "v1", C.key, None)
k_d = cache.answer_key("q", None, "v1", "other", None)
k_a = cache.answer_key("q", None, "v1", A.key, "p1")
check("shared key ignores the user only without private docs", k_c == k_d and k_a != k_c)
v1 = libs.common_version()
(LIB / "common" / "handbook" / "extra.txt").write_text("The library closes at six.", encoding="utf-8")
pending = libs.common_pending()
check("a common change is read in the background; saved answers wait for it", pending == ["handbook/extra.txt"]
      and libs.common_version() == v1, pending)
for _ in range(200):
    if libs._reloading is None:
        break
    time.sleep(0.05)
check("then a new version (old cache entries unused)", libs.common_version() != v1 and libs.common_pending() is None)
calls.clear()
ask(C, "When does the library open?")
check("after a common change the question is answered again", len(calls) == 1)

# ---------- /library ----------
print("/library")
outside = tmp / "outside.txt"
outside.write_text("server side file", encoding="utf-8")
r = ask(B, f"/library add {outside}")
check("a user cannot add a server file path", "Not added" in r and not (tenancy.user_dir(B) / "outside.txt").exists(), r)
r = ask(B, f"/library add {tenancy.user_dir(A) / 'notes.txt'}")
check("a user cannot copy another user's file", "Not added" in r and "alphasecret" not in texts_of(libs.for_user(B)), r)
r = ask(B, "/library add common https://example.org/page")
check("a user cannot add to common", "Not allowed" in r, r)
r = ask(B, "/library add handbook https://example.org/page")
check("nor to a common collection by name", "Not allowed" in r, r)
r = ask(B, "/library list")
check("/library list shows the user's own folder only", "alphasecret" not in r and "notes.txt" in r, r)
r = ask(ADMIN, f"/library add handbook {outside}")
check("an admin can add a file to a common collection", (LIB / "common" / "handbook" / "outside.txt").exists(), r)
r = ask(B, "/library remove ../" + tenancy.user_dir(A).name + "/notes.txt")
check("a user cannot remove another user's file", (tenancy.user_dir(A) / "notes.txt").exists(), r)
r = ask(B, "/web-import https://example.org/")
check("commands that write shared folders are off", "not available" in r, r)

# ---------- study guides and research per user (phase 2c) ----------
print("study guides and research")
tenancy.STUDY_DIR = tmp / "study"
tenancy.RESEARCH_DIR = tmp / "research"
check("each user's own guide in their own folder", tenancy.study_dir(A, tenancy.user_dir(A))
      != tenancy.study_dir(B, tenancy.user_dir(B)))
check("one shared guide per common collection", tenancy.study_dir(A, LIB / "common" / "handbook")
      == tenancy.study_dir(B, LIB / "common" / "handbook"))
r = ask(B, "/study-guide handbook")
check("a user cannot start building a common guide", "only an admin" in r, r)
r = ask(ADMIN, "/study-guide handbook")
code = server.CONFIRM_TAG.search(r)
check("an admin is asked to confirm building it", code is not None, r)
r = ask(B, "yes", [{"role": "user", "content": "/study-guide handbook"}, {"role": "assistant", "content": r}])
check("another user cannot confirm someone else's build", "Build" not in r and "built" not in r.lower(), r[:200])
check("the admin's confirmation is still waiting", code.group(1) in server._pending)
r = ask(A, "/study-guide my-documents")
check("a user may build a guide of their own documents", "Build the study guide for my-documents" in r, r)
check("no server paths in multi-user replies", "/" + "study" not in r and "tutor.py" not in r, r)
run_a = tenancy.RESEARCH_DIR / "users" / A.key / "20261219-000000-aaaaaa"
run_a.mkdir(parents=True)
(run_a / "state.json").write_text("{}")
check("research runs listed per user", "aaaaaa" in ask(A, "/research list") and "aaaaaa" not in ask(B, "/research list"))
server._long_jobs.acquire()
r = ask(B, "/research what does the handbook say")
server._long_jobs.release()
check("only one long job at a time", "another study guide or research run" in r, r)
import research as _research  # noqa: E402
_seen = {}
_real_run = _research.run
_research.run = lambda lib, q, **kw: _seen.update(kw) or {"report": "fake report", "path": "x", "reload": False,
                                                          "run_id": "r1", "status": "done"}
try:
    ask(A, "/research what does the handbook say")
    check("research searches common and own documents unless a collection is named",
          _seen.get("collection") is None, _seen.get("collection"))
    ask(A, "/research @handbook what does the handbook say")
    check("a named collection is still honored", _seen.get("collection") == "handbook", _seen.get("collection"))
finally:
    _research.run = _real_run

# ---------- HTTP ----------
print("HTTP")
try:
    from starlette.testclient import TestClient  # needs httpx (pip install -e ".[dev]")
except Exception as err:
    TestClient = None
    print(f"SKIP  HTTP checks: {err}")


class _Skip:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


with (TestClient(server.app, base_url="http://127.0.0.1:8000") if TestClient else _Skip()) as http:
  if http is not None:
      body = {"model": "document-search", "messages": [{"role": "user", "content": "When does the library open?"}]}
      auth = {"Authorization": "Bearer test-key"}
      r = http.post("/v1/chat/completions", json=body, headers=auth)
      check("no user header: refused", r.status_code == 403, r.status_code)
      r = http.post("/v1/chat/completions", json=body, headers={"x-openwebui-user-id": A.id})
      check("user header without the API key: refused", r.status_code == 401, r.status_code)
      hdr = {**auth, "x-openwebui-user-id": "rate-user", "x-openwebui-user-email": "r@example.org"}
      codes = [http.post("/v1/chat/completions", json=body, headers=hdr).status_code for _ in range(7)]
      check("rate limit per user (5 a minute)", codes[:5] == [200] * 5 and codes[5:] == [429, 429], codes)
      other = {**auth, "x-openwebui-user-id": "other-user"}
      check("another user is not limited by it", http.post("/v1/chat/completions", json=body,
                                                           headers=other).status_code == 200)
      import base64 as b64

      def up(uid, name, data):
          return http.post("/v1/library/upload", headers={**auth, "x-openwebui-user-id": uid},
                           json={"filename": name, "content": b64.b64encode(data).decode()})
      U = tenancy.User("uploader-id")
      r = up(U.id, "../../evil notes.txt", b"The heron password is 5150.")
      saved = r.json().get("saved")
      check("upload saved inside the user's own folder, name cleaned", r.status_code == 200 and saved == "evil_notes.txt"
            and (tenancy.user_dir(U) / saved).exists(), r.text)
      check("same file again is not added twice", up(U.id, "evil notes.txt", b"The heron password is 5150.").json()
            .get("saved") == "evil_notes.txt" and len(list(tenancy.user_dir(U).glob("*.txt"))) == 1)
      r = up(U.id, "run.sh", b"echo hi")
      check("unsupported file type refused", r.status_code == 400, r.text)
      r = http.post("/v1/library/upload", headers=auth, json={"filename": "a.txt", "content": ""})
      check("upload without a user refused", r.status_code == 403, r.status_code)
      r = http.post("/v1/library/upload", headers={"x-openwebui-user-id": U.id}, json={"filename": "a.txt", "content": ""})
      check("upload without the key refused", r.status_code == 401, r.status_code)
      def wait_indexed(u):
          for _ in range(600):
              if tenancy.indexing_status(tenancy.user_dir(u)) is None:
                  return True
              time.sleep(0.1)
          return False
      q = {"model": "document-search", "messages": [{"role": "user", "content": "What is the heron password?"}]}
      tenancy._set_status(tenancy.user_dir(U), ["big-book.pdf"], step="reading scanned pages: 40% done")
      t = http.post("/v1/chat/completions", headers={**auth, "x-openwebui-user-id": U.id}, json=q).json()
      t = t["choices"][0]["message"]["content"]
      check("while a file is being read, the reply says so at once", "Still reading **big-book.pdf" in t
            and "40% done" in t and "Added to your documents" not in t, t[:200])
      cache.client().delete(tenancy.INDEXING_KEY + tenancy.user_dir(U).name)
      check("indexing finishes and the status clears", wait_indexed(U))
      t = http.post("/v1/chat/completions", headers={**auth, "x-openwebui-user-id": U.id}, json=q).json()
      t = t["choices"][0]["message"]["content"]
      check("next answer says the file was added, and finds it", "Added to your documents: evil_notes.txt" in t
            and "5150" in t, t[:200])
      q2 = {"model": "document-search", "messages": [{"role": "user", "content": "And the heron password again?"}]}
      t2 = http.post("/v1/chat/completions", headers={**auth, "x-openwebui-user-id": U.id}, json=q2).json()
      check("the note is shown once", "Added to your documents" not in t2["choices"][0]["message"]["content"])
      t3 = http.post("/v1/chat/completions", headers={**auth, "x-openwebui-user-id": "someone-else"}, json=q).json()
      check("another user cannot find the uploaded file", "5150" not in t3["choices"][0]["message"]["content"])
      # Open WebUI's external document loader (start.sh): raw bytes by PUT, the stored name in X-Filename
      L = tenancy.User("loader-id")
      def put(uid, name, data, key=auth):
          return http.put("/v1/library/process", content=data, headers={**key, "x-openwebui-user-id": uid,
                          "content-type": "text/plain", "x-filename": name})
      r = put(L.id, "0f8c4db1-94b2-4df5-8236-8cc03f6029f5_owl%20facts.txt", b"The owl code is 7731.")
      check("attach-time upload saved under the user's own name", r.status_code == 200
            and (tenancy.user_dir(L) / "owl_facts.txt").exists()
            and r.json()["page_content"].startswith(server.UPLOAD_MARK), r.text)
      check("attach-time upload refuses a wrong type", put(L.id, "x_run.sh", b"echo").status_code == 400)
      check("attach-time upload needs the key", put(L.id, "a.txt", b"a", key={}).status_code == 401)
      check("attach-time upload needs a user", http.put("/v1/library/process", content=b"a",
            headers={**auth, "x-filename": "a.txt"}).status_code == 403)
      check("attach-time indexing finishes", wait_indexed(L))
      t = http.post("/v1/chat/completions", headers={**auth, "x-openwebui-user-id": L.id},
                    json={"model": "document-search", "messages": [{"role": "user", "content": "What is the owl code?"}]}).json()
      tagged = {"role": "user", "content": '<attached_files>\n<file type="file" id="1" name="owl.txt"/>\n'
                '</attached_files>\n\nWhat is the owl code?'}
      check("Open WebUI's attached-file list is not part of the question",
            server.text_of(tagged) == "What is the owl code?", server.text_of(tagged))
      check("attach-time upload is found by the next question", "7731" in t["choices"][0]["message"]["content"], t["choices"][0]["message"]["content"][:300])
      # a user deleted in Open WebUI (scripts/openwebui_user_events.py, scripts/webui_functions.py)
      from config import STORE_DIR
      from library import store_name
      ask_l = {"model": "document-search", "messages": [{"role": "user", "content": "What is the owl code?"}]}
      http.post("/v1/chat/completions", headers={**auth, "x-openwebui-user-id": L.id}, json=ask_l)
      lfolder = tenancy.user_dir(L)
      stores = list(STORE_DIR.glob(f"*/*/collections/{store_name(lfolder)}"))
      cached = [k for k in cache.client()._data if k.startswith(f"{cache.PREFIX}answer:user:{L.key}:")] \
          if hasattr(cache.client(), "_data") else ["n/a"]
      check("before: the user has a folder and a cached answer", lfolder.exists() and cached, (lfolder.exists(), cached))
      r = http.post("/v1/library/forget-user", headers={"x-openwebui-user-id": L.id}, json={"user_id": L.id})
      check("deleting needs the key", r.status_code == 401 and lfolder.exists(), r.status_code)
      r = http.post("/v1/library/forget-user", headers=auth, json={"user_id": L.id})
      check("a deleted user's documents, index and cached answers are gone", r.status_code == 200
            and not lfolder.exists() and not any(p.exists() for p in stores)
            and not any(k.startswith(f"{cache.PREFIX}answer:user:{L.key}:") for k in getattr(cache.client(), "_data", {}))
            and L.key in r.json()["deleted"], r.text)
      t = http.post("/v1/chat/completions", headers={**auth, "x-openwebui-user-id": L.id}, json=ask_l).json()
      check("a new account with the same id starts empty", "7731" not in t["choices"][0]["message"]["content"])
      still = tenancy.user_dir(U).exists()
      r = http.post("/v1/library/forget-user", headers=auth, json={"keep_user_ids": [U.id], "total": 2})
      check("start-up check with an incomplete user list deletes nothing", r.status_code == 400
            and tenancy.user_dir(U).exists() == still, r.text)
      V = tenancy.User("gone-id")
      put(V.id, "v.txt", b"The vole code is 99.")
      wait_indexed(V)
      real_keys = tenancy.user_keys
      tenancy.user_keys = lambda root=None: [U.key, V.key]   # only these two folders take part here
      try:
          r = http.post("/v1/library/forget-user", headers=auth, json={"keep_user_ids": [U.id, "owner-id"], "total": 2})
      finally:
          tenancy.user_keys = real_keys
      gone = list(r.json().get("deleted", {}))
      check("start-up check deletes only users Open WebUI no longer has", r.status_code == 200
            and gone == [V.key] and tenancy.user_dir(U).exists() and not tenancy.user_dir(V).exists(), r.text)
      models = [m["id"] for m in http.get("/v1/models", headers=auth).json()["data"]]
      check("model list names no private collection", tenancy.PRIVATE not in " ".join(models), models)

# ---------- cache backend ----------
print(f"cache backend ({cache.kind()})")
c = cache.client()
c.set(cache.PREFIX + "t", "1", ex=60)
check("set/get", (c.get(cache.PREFIX + "t") or b"") in ("1", b"1"))
check("rate counter counts", cache.allow("counter-user", 2) and cache.allow("counter-user", 2)
      and not cache.allow("counter-user", 2))
m = cache._Memory()
m.set("x", "y", ex=-1)
check("memory entries expire", m.get("x") is None)

# ---------- several questions at once (phase 2a) ----------
print("several questions at once")
import asyncio  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

import fairqueue  # noqa: E402
import picker  # noqa: E402

seen = {}


def configured(name, groups, pause):
    picker.configure({"condition_groups": groups})
    time.sleep(pause)   # the other thread configures meanwhile
    seen[name] = set(picker.CONDITION_GROUPS)


t1 = threading.Thread(target=configured, args=("one", {"plan": {"A": ["a"]}}, 0.3))
t2 = threading.Thread(target=configured, args=("two", {"term": {"B": ["b"]}}, 0.0))
t1.start(); time.sleep(0.1); t2.start(); t1.join(); t2.join()
check("each thread keeps its own collection's condition groups", seen == {"one": {"plan"}, "two": {"term"}}, seen)


async def queue_order():
    q = fairqueue.FairQueue(1, per_user=3)
    order = []

    async def ask_q(user, n):
        await q.acquire(user)
        order.append(f"{user}{n}")
        await asyncio.sleep(0.01)
        q.release()

    await q.acquire("x")   # hold the only slot while everyone queues
    tasks = [asyncio.create_task(ask_q("a", i)) for i in range(3)]
    await asyncio.sleep(0)
    tasks += [asyncio.create_task(ask_q("b", 0)), asyncio.create_task(ask_q("c", 0))]
    await asyncio.sleep(0)
    full = False
    try:
        await asyncio.wait_for(q.acquire("a"), 0.01)
    except fairqueue.QueueFull:
        full = True
    q.release()
    await asyncio.gather(*tasks)
    return order, full, q.busy


order, full, busy = asyncio.run(queue_order())
check("users take turns: one busy user does not block the others", order[:3] == ["a0", "b0", "c0"], order)
check("at most 3 waiting questions per user", full)
check("every slot is returned", busy == 0, busy)


async def cancelled_wait():
    q = fairqueue.FairQueue(1)
    await q.acquire("x")
    t = asyncio.create_task(q.acquire("y"))
    await asyncio.sleep(0)
    t.cancel()
    try:
        await t
    except asyncio.CancelledError:
        pass
    q.release()
    return q.busy, q.waiting()


check("a client that leaves while waiting frees its place", asyncio.run(cancelled_wait()) == (0, 0))

try:
    import httpx
except ImportError:
    httpx = None
if httpx is None:
    print("SKIP  parallel HTTP check: httpx not installed")
else:
    def slow_answer(index, question, extra_context=None):
        time.sleep(0.5)
        return fake_answer(index, question, extra_context)

    async def two_at_once():
        rag.answer_question = slow_answer
        server._queue = fairqueue.FairQueue(2)
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as http:
            def req(uid, q):
                return http.post("/v1/chat/completions", headers={"Authorization": "Bearer test-key",
                                 "x-openwebui-user-id": uid},
                                 json={"model": "document-search", "messages": [{"role": "user", "content": q}]})
            t = time.time()
            rs = await asyncio.gather(req("p1", "How many books can members borrow? one"),
                                      req("p2", "How many books can members borrow? two"))
            took = time.time() - t
        rag.answer_question = fake_answer
        return [r.status_code for r in rs], took

    codes, took = asyncio.run(two_at_once())
    check("two users are answered side by side (2 slots)", codes == [200, 200] and took < 0.95, (codes, took))

# ---------- admin command line ----------
print("admin command line")
check("a user's folder notes its owner", tenancy.folder_of_email("c@example.org") == tenancy.user_dir(C))
check("unknown email: no folder", tenancy.folder_of_email("nobody@example.org") is None)

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{'all passed' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
