"""Offline checks for the library as an A2A agent (src/a2a_agent.py): the agent card, the API key,
a question run as a task with progress and an answer artifact, refused commands, and in multi-user
mode the signed user token. No Ollama needed; skipped when a2a-sdk is not installed.

    python tests/test_a2a.py
"""
import asyncio
import os
import sys
import time
import uuid
from pathlib import Path

os.environ["RAG_A2A"] = "1"
os.environ["RAG_API_KEY"] = "a2a-test-key"
os.environ.setdefault("RAG_TRACE", "0")
os.environ["RAG_WARMUP"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

failed = 0


def check(name, ok, detail=""):
    global failed
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if not ok and detail else ""))
    failed += not ok


try:
    import a2a  # noqa: F401
    import httpx
except ImportError as err:
    print(f"SKIP  A2A checks: {err} (pip install -e '.[a2a,dev]')")
    sys.exit(0)

import jobs  # noqa: E402
import server  # noqa: E402
from a2a.client import ClientConfig, create_client  # noqa: E402
from a2a.types import Message, Part, Role, SendMessageRequest  # noqa: E402

calls = []


def fake_respond(messages, collection=None, user=None):
    import research
    q = messages[-1]["content"]
    calls.append((q, user.key if user else None, getattr(research._read_only, "on", False)))
    jobs.report("writing the summary")
    time.sleep(1.2)
    return f"Answer to {q}.\n\n_Sources: book.pdf, page 4. Reply **evidence** to see the quotes._", {"status": "answered"}


server.respond = fake_respond
server.get_library = lambda: None
server.start_watcher = lambda: None
AUTH = {"Authorization": "Bearer a2a-test-key"}


async def run_task(http, text, headers=None):
    resp = await http.get("/.well-known/agent-card.json")
    from google.protobuf.json_format import ParseDict
    from a2a.types import AgentCard
    card = ParseDict(resp.json(), AgentCard(), ignore_unknown_fields=True)
    client = await create_client(card, client_config=ClientConfig(httpx_client=http, streaming=True))
    msg = Message(message_id=uuid.uuid4().hex, role=Role.ROLE_USER, parts=[Part(text=text)])
    events = []
    async for ev in client.send_message(SendMessageRequest(message=msg)):
        events.append(ev)
    return card, events


def states(events):
    out = []
    for ev in events:
        if ev.HasField("status_update"):
            st = ev.status_update.status
            note = " ".join(p.text for p in st.message.parts) if st.HasField("message") else ""
            out.append((st.state, note))
    return out


def artifacts(events):
    return {ev.artifact_update.artifact.name: " ".join(p.text for p in ev.artifact_update.artifact.parts)
            for ev in events if ev.HasField("artifact_update")}


async def main():
    from a2a.types import TaskState
    from starlette.testclient import TestClient
    with TestClient(server.app, base_url="http://127.0.0.1:8000"):   # runs the lifespan (the fair queue)
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000", headers=AUTH) as http:
            card, events = await run_task(http, "summarize the chapter on nearby friends")
            check("the agent card lists the three skills", [s.id for s in card.skills] == ["ask", "summarize", "research"]
                  and card.capabilities.streaming, [s.id for s in card.skills])
            st = states(events)
            check("the task reports its steps while working", any(s == TaskState.TASK_STATE_WORKING and "writing the summary" in n
                                                                  for s, n in st), st)
            check("then completes", st and st[-1][0] == TaskState.TASK_STATE_COMPLETED, st[-1:])
            art = artifacts(events)
            check("agents' requests run read-only (no web pages added for them)", calls and calls[-1][2] is True, calls)
            check("with the answer as an artifact", "Answer to summarize the chapter on nearby friends." in art.get("answer", ""), art)
            n = len(calls)
            _, events = await run_task(http, "/library add https://example.org")
            check("library commands from other agents are refused, nothing runs",
                  states(events)[-1][0] == TaskState.TASK_STATE_REJECTED and len(calls) == n, states(events))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as http:
            r = await http.post("/a2a", json={"jsonrpc": "2.0", "id": 1, "method": "SendMessage", "params": {}})
            check("no API key: refused", r.status_code == 401, r.status_code)
            r = await http.get("/.well-known/agent-card.json")
            check("the card itself is public", r.status_code == 200)
        server.MULTIUSER = True
        try:
            async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000", headers=AUTH) as http:
                n = len(calls)
                _, events = await run_task(http, "what is the heron password?")
                check("multi-user: no signed user token, the task asks for it and nothing runs",
                      states(events)[-1][0] == TaskState.TASK_STATE_AUTH_REQUIRED and len(calls) == n, states(events))
        finally:
            server.MULTIUSER = False
        check("the queue turn was given back", server._queue.busy == 0, server._queue.busy)

asyncio.run(main())
print("\nall passed" if not failed else f"\n{failed} FAILED")
sys.exit(1 if failed else 0)
