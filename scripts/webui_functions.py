"""Install or update this project's Open WebUI functions (multi-user mode), and remove the documents
of users deleted while the server was down. Run by scripts/start.sh once Open WebUI answers:

    python3 -I scripts/webui_functions.py <Open WebUI url> <secrets folder> [<document server url>]

Signs in as admin@localhost (password from <secrets folder>/webui-login.txt, never printed), then
makes sure these functions are present with the current code and active:
  ldl_upload        scripts/openwebui_upload_filter.py, global (applied to every chat)
  ldl_user_events   scripts/openwebui_user_events.py: a deleted user's documents are deleted at once
Then, with the document server's url, sends it every user Open WebUI has (POST /v1/library/forget-user
with keep_user_ids): the server deletes the folders of anyone else. Uses Open WebUI's own admin API,
so a change in its database layout does not break it. Standard library only.
"""
import os
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUNCTIONS = [
    {"id": "ldl_upload", "name": "Local Document Library uploads", "file": "openwebui_upload_filter.py",
     "description": "Files attached in the chat go to the sender's own documents.", "global": True},
    {"id": "ldl_user_events", "name": "Local Document Library user deletion", "file": "openwebui_user_events.py",
     "description": "Deleting a user also deletes their private documents and index.", "global": False},
]


def call(base: str, path: str, token: str | None = None, body: dict | None = None):
    req = urllib.request.Request(base + path, method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.loads(r.read() or b"null")
    except urllib.error.HTTPError as err:
        if err.code == 404 or (err.code == 401 and "/functions/id/" in path):
            return None
        raise SystemExit(f"{base} refused {path}: HTTP {err.code} {err.read()[:200]!r}")


def install(base: str, token: str, fn: dict) -> str:
    form = {"id": fn["id"], "name": fn["name"], "content": (ROOT / "scripts" / fn["file"]).read_text(),
            "meta": {"description": fn["description"]}}
    current = call(base, f"/api/v1/functions/id/{fn['id']}", token)
    if current is None:
        current = call(base, "/api/v1/functions/create", token, form)
        what = "installed"
    elif current.get("content") != form["content"]:
        current = call(base, f"/api/v1/functions/id/{fn['id']}/update", token, form)
        what = "updated"
    else:
        what = "up to date"
    if not current.get("is_active"):
        current = call(base, f"/api/v1/functions/id/{fn['id']}/toggle", token, {})
    if fn["global"] and not current.get("is_global"):
        current = call(base, f"/api/v1/functions/id/{fn['id']}/toggle/global", token, {})
    ok = current.get("is_active") and (current.get("is_global") or not fn["global"])
    return f"{fn['name']}: {what}" + ("" if ok else " but NOT active: check Admin Panel > Functions")


def sweep(base: str, token: str, server: str) -> str:
    """Delete the documents of users Open WebUI no longer has (deleted while the server was down)."""
    users = call(base, "/api/v1/users/all", token) or {}
    ids = [u["id"] for u in users.get("users", []) if u.get("id")]
    if not ids or len(ids) != users.get("total"):
        return "user check skipped: Open WebUI's user list was incomplete"
    key = os.environ.get("RAG_API_KEY", "")
    req = urllib.request.Request(server + "/library/forget-user", method="POST",
                                 data=json.dumps({"keep_user_ids": ids, "total": len(ids)}).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        deleted = json.loads(r.read()).get("deleted") or {}
    return (f"deleted the documents of {len(deleted)} user(s) no longer in Open WebUI" if deleted
            else "no documents of deleted users")


def main(base: str, secrets: Path, server: str | None = None) -> None:
    login = dict(line.split(": ", 1) for line in (secrets / "webui-login.txt").read_text().splitlines()
                 if ": " in line)
    token = call(base, "/api/v1/auths/signin", body={"email": login["email"], "password": login["password"]})["token"]
    for fn in FUNCTIONS:
        print(install(base, token, fn) + ".")
    if server:
        print(f"Users: {sweep(base, token, server.rstrip('/'))}.")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
