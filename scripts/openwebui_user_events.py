"""
title: Local Document Library user deletion
description: When an admin deletes a user, that user's private documents and index are deleted too (multi-user mode).
version: 1
"""
# This file is an Open WebUI "event function". scripts/webui_functions.py installs it into Open WebUI
# (Admin Panel > Functions) when scripts/start.sh runs with RAG_MULTIUSER=1; it runs inside Open WebUI.
#
# Open WebUI (0.13.5) sends every event to the active event functions; on "user.deleted" this one tells
# the document server at once (POST /v1/library/forget-user), and the server permanently deletes that
# user's documents, their index, study guides, research runs and cached answers. If the server is down
# at that moment the event is lost (Open WebUI does not retry); start.sh then cleans up at the next start
# (scripts/webui_functions.py compares Open WebUI's users with the server's folders).
# The server address and key are the ones Open WebUI already uses for the document model
# (OPENAI_API_BASE_URLS, OPENAI_API_KEYS, set by start.sh), so nothing secret is stored here.
import asyncio
import json
import os
import urllib.request


def _forget(user_id: str) -> str:
    url = (os.environ.get("OPENAI_API_BASE_URLS") or "http://127.0.0.1:8000/v1").split(";")[0].rstrip("/")
    key = (os.environ.get("OPENAI_API_KEYS") or "").split(";")[0]
    req = urllib.request.Request(url + "/library/forget-user", data=json.dumps({"user_id": user_id}).encode(),
                                 method="POST", headers={"Content-Type": "application/json",
                                                         "Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode()


class Event:
    async def event(self, event: dict) -> None:
        if event.get("event") != "user.deleted":
            return
        subject = event.get("subject") or {}
        if subject.get("type") == "user" and subject.get("id"):
            try:
                print(f"[ldl] user deleted: {await asyncio.to_thread(_forget, str(subject['id']))}", flush=True)
            except Exception as err:   # the server is down: start.sh cleans up at the next start
                print(f"[ldl] could not delete the user's documents now: {err}", flush=True)
