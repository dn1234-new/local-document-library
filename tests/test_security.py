"""Offline checks of the protections in front of the chat server (src/server.py refused())
and of scripts/webui_admin.py.   python tests/test_security.py
"""
import importlib.util
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("RAG_TRACE", "0")
os.environ["RAG_PORT"] = "8000"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import server  # noqa: E402

failures = 0


def check(name, ok):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}")


def status(method="GET", **headers):
    h = {"host": "127.0.0.1:8000", **{k.replace("_", "-"): v for k, v in headers.items()}}
    why = server.refused(method, h)
    return why[0] if why else 200


check("local host name passes", status() == 200)
check("localhost passes", status(host="localhost:8000") == 200)
check("another host name is refused (DNS rebinding)", status(host="evil.example:8000") == 421)
check("a host name that only starts with localhost is refused", status(host="localhost.evil.example") == 421)
check("missing Host is refused", server.refused("GET", {}) is not None)
check("Origin of another site is refused", status(origin="https://evil.example") == 403)
check("Origin 'null' (sandboxed page) is refused", status(origin="null") == 403)
check("own origin passes", status(origin="http://127.0.0.1:8000") == 200)
check("Sec-Fetch-Site cross-site is refused", status(sec_fetch_site="cross-site") == 403)
check("POST as text/plain is refused", status("POST", content_type="text/plain") == 415)
check("POST as form is refused", status("POST", content_type="application/x-www-form-urlencoded") == 415)
check("POST without a type is refused", status("POST") == 415)
check("POST as JSON passes", status("POST", content_type="application/json; charset=utf-8") == 200)

# webui_admin.py: a new password file, then an old no-login account gets that password.
spec = importlib.util.spec_from_file_location("webui_admin", ROOT / "scripts" / "webui_admin.py")
admin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(admin)
d = Path(tempfile.mkdtemp())
pw = admin.saved_password(d)
f = d / "webui-login.txt"
check("password file is readable only by its owner", (f.stat().st_mode & 0o077) == 0)
check("password is long and random", len(pw) >= 20 and pw != admin.saved_password(Path(tempfile.mkdtemp())))
check("the same password is kept on the next start", admin.saved_password(d) == pw)
check("no database yet: Open WebUI makes the account", admin.sync_account(d / "webui.db", pw) == "new")
try:
    import bcrypt
except ImportError:
    bcrypt = None
    print("SKIP  password change checks (bcrypt not installed; Open WebUI's Python has it)")
if bcrypt:
    db = d / "webui.db"
    con = sqlite3.connect(db)
    con.execute("create table auth (id text, email text, password text, active int, mfa text, session_stamp text)")
    con.execute("insert into auth values ('u1', 'admin@localhost', ?, 1, null, 'old')",
                (bcrypt.hashpw(b"admin", bcrypt.gensalt()).decode(),))
    con.commit()
    check("old 'admin' password is replaced", admin.sync_account(db, pw) == "changed")
    hashed, stamp = con.execute("select password, session_stamp from auth").fetchone()
    check("new password works", bcrypt.checkpw(pw.encode(), hashed.encode()))
    check("old password no longer works", not bcrypt.checkpw(b"admin", hashed.encode()))
    check("earlier sign-ins are ended (new session stamp)", stamp != "old")
    check("nothing to do on the next start", admin.sync_account(db, pw) == "ok")
    con.close()

print(f"\n{failures} failed")
sys.exit(1 if failures else 0)
