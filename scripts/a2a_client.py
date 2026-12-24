"""Send a question to an A2A agent and watch the task: its steps while it works, then its artifacts.
A small client for trying the library as an A2A agent (src/a2a_agent.py, RAG_A2A=1).

    .venv/bin/python scripts/a2a_client.py "Summarize the chapter on Nearby Friends"
    .venv/bin/python scripts/a2a_client.py --url http://127.0.0.1:8000 --key <RAG_API_KEY> "question"

The key defaults to RAG_API_KEY, else the one start.sh keeps in .install/api_key (if present).
"""
import argparse
import asyncio
import os
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def default_key() -> str:
    if os.environ.get("RAG_API_KEY"):
        return os.environ["RAG_API_KEY"]
    f = ROOT / ".install" / "api_key"
    return f.read_text().strip() if f.exists() else ""


async def main(url: str, key: str, question: str, user_jwt: str | None) -> None:
    import httpx
    from a2a.client import A2ACardResolver, ClientConfig, create_client
    from a2a.types import Message, Part, Role, SendMessageRequest
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    if user_jwt:
        headers["X-OpenWebUI-User-Jwt"] = user_jwt
    t0 = time.time()
    async with httpx.AsyncClient(headers=headers, timeout=None) as http:
        card = await A2ACardResolver(http, url).get_agent_card()
        print(f"Agent: {card.name} - skills: {', '.join(s.name for s in card.skills)}")
        client = await create_client(card, client_config=ClientConfig(httpx_client=http, streaming=True))
        msg = Message(message_id=uuid.uuid4().hex, role=Role.ROLE_USER, parts=[Part(text=question)])
        async for ev in client.send_message(SendMessageRequest(message=msg)):
            if ev.HasField("status_update"):
                st = ev.status_update.status
                note = " ".join(p.text for p in st.message.parts) if st.HasField("message") else ""
                state = type(st).DESCRIPTOR.fields_by_name["state"].enum_type.values_by_number[st.state].name
                print(f"[{time.time() - t0:6.1f} s] {state.replace('TASK_STATE_', '').lower():14} {note}")
            elif ev.HasField("artifact_update"):
                a = ev.artifact_update.artifact
                print(f"\n--- {a.name} ---\n" + "\n".join(p.text for p in a.parts) + "\n")
            elif ev.HasField("task"):
                print(f"[{time.time() - t0:6.1f} s] task {ev.task.id}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--url", default=f"http://127.0.0.1:{os.environ.get('RAG_PORT', '8000')}")
    ap.add_argument("--key", default=default_key())
    ap.add_argument("--user-jwt", help="multi-user mode: a signed user token (see src/tenancy.py)")
    a = ap.parse_args()
    asyncio.run(main(a.url, a.key, a.question, a.user_jwt))
