"""
title: Local Document Library uploads
description: Files attached in the chat go to the sender's own documents in the Local Document Library (multi-user mode).
version: 3
"""
# This file is an Open WebUI "filter function". scripts/webui_functions.py installs it into Open WebUI
# (Admin Panel > Functions) when scripts/start.sh runs with RAG_MULTIUSER=1; it runs inside Open WebUI,
# not in this project's Python.
#
# For each file attached to a chat message it reads the stored file (only the sender's own files)
# and sends it to the document server's POST /v1/library/upload with the sender's id and email,
# the same way Open WebUI sends them with questions. file_handler = True tells Open WebUI not to
# process the file itself: our server reads it, with page numbers, into the sender's private folder.
# The server address and key are the ones Open WebUI already uses for the document model
# (OPENAI_API_BASE_URLS, OPENAI_API_KEYS, set by start.sh), so nothing secret is stored here.
# Written for Open WebUI 0.13.5 (the version install.sh pins).
import asyncio
import base64
import json
import os
import urllib.error
import urllib.request

from pydantic import BaseModel


def _server() -> tuple[str, str]:
    url = (os.environ.get("OPENAI_API_BASE_URLS") or "http://127.0.0.1:8000/v1").split(";")[0].rstrip("/")
    key = (os.environ.get("OPENAI_API_KEYS") or "").split(";")[0]
    return url, key


def _who(user: dict) -> dict:
    """The sender, the way Open WebUI sends it with questions: a signed token when
    FORWARD_USER_INFO_HEADER_JWT_SECRET is set (start.sh sets it), else plain headers."""
    secret = (os.environ.get("FORWARD_USER_INFO_HEADER_JWT_SECRET") or "").strip()
    if secret:
        import time
        import jwt   # PyJWT, installed with Open WebUI
        now = int(time.time())
        token = jwt.encode({"sub": str(user.get("id", "")), "email": str(user.get("email", "")),
                            "name": str(user.get("name", "")), "role": str(user.get("role", "")),
                            "iss": "open-webui", "iat": now, "exp": now + 300}, secret, algorithm="HS256")
        return {"X-OpenWebUI-User-Jwt": token}
    return {"X-OpenWebUI-User-Id": user.get("id", ""), "X-OpenWebUI-User-Email": user.get("email", "")}


def _send(user: dict, filename: str, data: bytes) -> str:
    url, key = _server()
    body = json.dumps({"filename": filename, "content": base64.b64encode(data).decode()}).encode()
    req = urllib.request.Request(url + "/library/upload", data=body, method="POST", headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}", **_who(user)})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return f"added {json.loads(r.read())['saved']}"
    except urllib.error.HTTPError as err:
        try:
            why = json.loads(err.read())["error"]["message"]
        except Exception:
            why = f"HTTP {err.code}"
        return f"not added: {why}"
    except Exception as err:
        return f"not added: {type(err).__name__}: {err}"


class Filter:
    file_handler = True   # Open WebUI leaves attached files to this filter

    class Valves(BaseModel):
        pass

    def __init__(self):
        self.valves = self.Valves()

    async def inlet(self, body: dict, __user__: dict | None = None, __metadata__: dict | None = None,
                    __event_emitter__=None) -> dict:
        files = ((__metadata__ or {}).get("files") or (body.get("metadata") or {}).get("files")
                 or body.get("files") or [])
        if not files or not __user__:
            return body
        from open_webui.models.files import Files
        from open_webui.storage.provider import Storage
        done = []
        for item in files:
            fid = item.get("id") or (item.get("file") or {}).get("id")
            if not fid or item.get("type") not in (None, "file"):
                continue
            f = await Files.get_file_by_id_and_user_id(fid, __user__["id"])   # only the sender's own files
            if f is None or not f.path:
                continue
            if str((f.data or {}).get("content") or "").startswith("[Local Document Library]"):
                continue   # the server already took it when it was attached (start.sh: external loader)
            if __event_emitter__:
                await __event_emitter__({"type": "status", "data": {"description": f"Adding {f.filename}...",
                                                                     "done": False}})
            path = await asyncio.to_thread(Storage.get_file, f.path)
            data = await asyncio.to_thread(lambda: open(path, "rb").read())
            done.append(f"{f.filename}: " + await asyncio.to_thread(_send, __user__, f.filename, data))
        if __event_emitter__ and done:
            await __event_emitter__({"type": "status", "data": {"description": "; ".join(done), "done": True}})
        return body
