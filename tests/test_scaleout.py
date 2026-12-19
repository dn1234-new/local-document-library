"""Offline checks for multi-user phase 2d: signed user identity, one index writer at a time across
processes, and background indexing. With TEST_VALKEY_URL (a running Valkey or Redis-protocol server)
it also checks the Valkey lock and the indexing worker's queue.
    python tests/test_scaleout.py
"""
import base64
import hashlib
import hmac
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path

import numpy as np

tmp = Path(tempfile.mkdtemp())
os.environ.update({"RAG_MULTIUSER": "1", "RAG_LIBRARY_DIR": str(tmp / "library"), "RAG_TRACE": "0",
                   "RAG_VALKEY_URL": os.environ.get("TEST_VALKEY_URL", "")})
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import embedder  # noqa: E402
import ingest  # noqa: E402
import locks  # noqa: E402
import rag  # noqa: E402
import tenancy  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def fake_vec(text, dim=64):
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().split():
        v[zlib.crc32(w.encode()) % dim] += 1
    v[0] += .01
    return v


embedder.embed_texts = lambda ts: [fake_vec(t) for t in ts]
rag.embed_query, rag.embed_texts = fake_vec, embedder.embed_texts
ingest.CACHE = rag.CACHE = tmp / "cache"
ingest.STORE_DIR = tmp / "store"
locks.LOCK_DIR = tmp / "locks"


def b64(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def make_jwt(claims, secret, alg="HS256"):
    head = b64(json.dumps({"alg": alg, "typ": "JWT"}).encode())
    body = b64(json.dumps(claims).encode())
    sig = b64(hmac.new(secret.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest())
    return f"{head}.{body}.{sig}"


# ---------- signed identity ----------
print("signed identity")
S = "s3cret-for-tests"
now = time.time()
good = make_jwt({"sub": "u1", "email": "u1@example.org", "role": "user", "exp": now + 60}, S)
check("valid token accepted", (tenancy.verify_jwt(good, S) or {}).get("sub") == "u1")
check("wrong secret refused", tenancy.verify_jwt(good, "other") is None)
check("expired token refused", tenancy.verify_jwt(make_jwt({"sub": "u1", "exp": now - 1}, S), S) is None)
check("alg none refused", tenancy.verify_jwt(make_jwt({"sub": "u1", "exp": now + 60}, S, alg="none"), S) is None)
h, b, sig = good.split(".")
forged = f"{h}.{b64(json.dumps({'sub': 'u2', 'exp': now + 60}).encode())}.{sig}"
check("changed claims refused", tenancy.verify_jwt(forged, S) is None)
check("garbage refused", tenancy.verify_jwt("not.a.token", S) is None and tenancy.verify_jwt("", S) is None)
try:
    import jwt as pyjwt   # Open WebUI signs with PyJWT; check we read its tokens when it is installed
    t = pyjwt.encode({"sub": "u9", "exp": int(now) + 60, "iss": "open-webui"}, S, algorithm="HS256")
    check("a PyJWT token verifies", (tenancy.verify_jwt(t, S) or {}).get("sub") == "u9")
except ImportError:
    print("SKIP  PyJWT not installed")
tenancy.JWT_SECRET = S
check("with a secret, plain user headers are refused",
      tenancy.user_from_headers({"x-openwebui-user-id": "u1"}) is None)
u = tenancy.user_from_headers({"x-openwebui-user-jwt": good})
check("with a secret, the signed user is used", u is not None and u.id == "u1" and not u.is_admin)
adm = make_jwt({"sub": "a1", "email": "boss@example.org", "role": "admin", "exp": now + 60}, S)
check("Open WebUI admin role makes an admin", tenancy.user_from_headers({"x-openwebui-user-jwt": adm}).is_admin)
tenancy.JWT_SECRET = ""

# ---------- one writer per index ----------
print("one writer per index")
order = []


def hold(name, secs):
    with locks.index_lock("store-x"):
        order.append(f"{name} in")
        time.sleep(secs)
        order.append(f"{name} out")


t1 = threading.Thread(target=hold, args=("a", 0.4))
t1.start(); time.sleep(0.1)
t2 = threading.Thread(target=hold, args=("b", 0))
t2.start(); t1.join(); t2.join()
check("the second writer waits for the first", order == ["a in", "a out", "b in", "b out"], order)
t1 = threading.Thread(target=hold, args=("a", 0.6))
t1.start(); time.sleep(0.1)
try:
    with locks.index_lock("store-x", wait=0.2):
        timed_out = False
except locks.LockTimeout:
    timed_out = True
t1.join()
check("waiting gives up after its time", timed_out)
code = ("import sys,time; sys.path.insert(0,'src'); import locks; from pathlib import Path; "
        f"locks.LOCK_DIR=Path({str(tmp / 'locks')!r}); "
        "cm=locks.index_lock('store-y'); cm.__enter__(); print('held', flush=True); time.sleep(1.0)")
p = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdout=subprocess.PIPE, text=True,
                     env={**os.environ, "RAG_VALKEY_URL": os.environ["RAG_VALKEY_URL"]})
p.stdout.readline()
t = time.time()
with locks.index_lock("store-y"):
    waited = time.time() - t
p.wait()
check(f"the lock holds across processes ({locks.__name__}, {'valkey' if os.environ['RAG_VALKEY_URL'] else 'file'})",
      waited > 0.5, round(waited, 2))

# ---------- background indexing ----------
print("background indexing")
user = tenancy.User("indexed-user")
d = tenancy.user_dir(user, create=True)
(d / "notes.txt").write_text("The osprey nests by the river. " * 5, encoding="utf-8")
how = tenancy.request_index(d)
if how == "thread":
    deadline = time.time() + 30
    while time.time() < deadline and not any((tmp / "store").rglob("*.lance")):
        time.sleep(0.2)
    time.sleep(0.5)
else:
    import indexer
    import valkey
    indexer.run_once(valkey.Valkey.from_url(os.environ["RAG_VALKEY_URL"], socket_timeout=30), timeout=5)
check(f"an upload's folder is indexed in the background ({how})", any((tmp / "store").rglob("*.lance")))
libs = tenancy.Libraries()
lib = libs.for_user(user)
check("the next question finds it ready", tenancy.PRIVATE in lib.indexes and
      "osprey" in " ".join(c.page_content for c in lib.indexes[tenancy.PRIVATE].chunks))
if how == "queued":
    import indexer
    import valkey
    c = valkey.Valkey.from_url(os.environ["RAG_VALKEY_URL"], socket_timeout=30)
    c.rpush(tenancy.INDEX_QUEUE, "/etc")
    check("the worker ignores folders outside the library", indexer.run_once(c, timeout=2) is None)

import shutil  # noqa: E402
shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{'all passed' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
