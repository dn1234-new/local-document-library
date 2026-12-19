"""Install or update the upload filter in Open WebUI (multi-user mode). Run by scripts/start.sh once
Open WebUI answers, with RAG_MULTIUSER=1:

    python3 -I scripts/webui_functions.py <Open WebUI url> <secrets folder>

Signs in as admin@localhost (password from <secrets folder>/webui-login.txt, never printed), then
makes sure the function "ldl_upload" (scripts/openwebui_upload_filter.py) is present with the
current code, active, and global (applied to every chat). Uses Open WebUI's own admin API, so a
change in its database layout does not break it. Standard library only.
"""
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUNCTION_ID = "ldl_upload"
SOURCE = ROOT / "scripts" / "openwebui_upload_filter.py"


def call(base: str, path: str, token: str | None = None, body: dict | None = None):
    req = urllib.request.Request(base + path, method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b"null")
    except urllib.error.HTTPError as err:
        if err.code == 404 or (err.code == 401 and "/functions/id/" in path):
            return None
        raise SystemExit(f"Open WebUI refused {path}: HTTP {err.code} {err.read()[:200]!r}")


def main(base: str, secrets: Path) -> None:
    login = dict(line.split(": ", 1) for line in (secrets / "webui-login.txt").read_text().splitlines()
                 if ": " in line)
    token = call(base, "/api/v1/auths/signin", body={"email": login["email"], "password": login["password"]})["token"]
    form = {"id": FUNCTION_ID, "name": "Local Document Library uploads", "content": SOURCE.read_text(),
            "meta": {"description": "Files attached in the chat go to the sender's own documents."}}
    current = call(base, f"/api/v1/functions/id/{FUNCTION_ID}", token)
    if current is None:
        current = call(base, "/api/v1/functions/create", token, form)
        what = "installed"
    elif current.get("content") != form["content"]:
        current = call(base, f"/api/v1/functions/id/{FUNCTION_ID}/update", token, form)
        what = "updated"
    else:
        what = "up to date"
    if not current.get("is_active"):
        current = call(base, f"/api/v1/functions/id/{FUNCTION_ID}/toggle", token, {})
    if not current.get("is_global"):
        current = call(base, f"/api/v1/functions/id/{FUNCTION_ID}/toggle/global", token, {})
    ok = current.get("is_active") and current.get("is_global")
    print(f"Upload filter {what}{'' if ok else ' but NOT active and global: check Admin Panel > Functions'}.")


if __name__ == "__main__":
    main(sys.argv[1].rstrip("/"), Path(sys.argv[2]))
