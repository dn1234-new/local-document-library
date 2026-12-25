"""Asking other library agents over A2A (step B): a question goes to each agent as a task, and what
comes back is the agent's status and quotes (file, page, text), never its prose alone.

Used by research (src/research.py --agents) to hand its searches to library agents instead of
searching in the same process. An agent is given as a URL (the server, e.g. http://127.0.0.1:8000),
optionally with "#as=<email>" for multi-user mode: a signed user token for that Open WebUI account is
made on this machine (local testing only; see local_token). The API key is RAG_API_KEY, else the
one start.sh keeps in .install/api_key.

An agent that fails, refuses or does not answer in time is reported as such (status "error") and
the caller goes on without it.
"""
import asyncio
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT = float(os.environ.get("RAG_A2A_AGENT_TIMEOUT", "600"))   # seconds for one task


@dataclass
class Agent:
    url: str
    key: str = ""
    as_email: str = ""
    user_jwt: str = ""

    @property
    def name(self) -> str:
        return self.url + (f" as {self.as_email}" if self.as_email else "")


def default_key() -> str:
    if os.environ.get("RAG_API_KEY"):
        return os.environ["RAG_API_KEY"]
    f = ROOT / ".install" / "api_key"
    return f.read_text().strip() if f.exists() else ""


def parse_agents(text: str) -> list[Agent]:
    """'http://a:8000, http://a:8000#as=x@y' -> [Agent, Agent]."""
    out = []
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        url, _, frag = item.partition("#")
        email = frag[3:] if frag.startswith("as=") else ""
        out.append(Agent(url.rstrip("/"), default_key(), email))
    return out


def local_token(email: str, root: Path | None = None) -> str:
    """A signed user token (HS256, 10 minutes) for one Open WebUI account on this machine, made the way
    Open WebUI makes it: the account's id from .webui-data/webui.db, signed with .install/user_jwt_secret.
    For local tests of multi-user mode only."""
    import base64
    import hashlib
    import hmac
    import json
    import sqlite3
    root = Path(root or ROOT)
    secret = (root / ".install" / "user_jwt_secret").read_text().strip()
    db = sqlite3.connect(f"file:{root / '.webui-data' / 'webui.db'}?mode=ro", uri=True)
    try:
        row = db.execute('SELECT id, role FROM "user" WHERE lower(email) = lower(?)', (email,)).fetchone()
    finally:
        db.close()
    if not row:
        raise ValueError(f"no Open WebUI account with the email {email}")

    def b64(data: bytes) -> str:
        return base64.urlsafe_b64encode(data).rstrip(b"=").decode()
    head = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = b64(json.dumps({"sub": row[0], "email": email, "role": row[1], "exp": int(time.time()) + 600}).encode())
    sig = b64(hmac.new(secret.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest())
    return f"{head}.{body}.{sig}"


def headers_for(agent: Agent) -> dict:
    h = {"Authorization": f"Bearer {agent.key}"} if agent.key else {}
    jwt = agent.user_jwt or (local_token(agent.as_email) if agent.as_email else "")
    if jwt:
        h["X-OpenWebUI-User-Jwt"] = jwt
    return h


async def ask_async(agent: Agent, text: str, http=None, on_status=None) -> dict:
    """One task on one agent. Returns {agent, status, answer, quotes, tokens, seconds, error?}."""
    import httpx
    from a2a.client import A2ACardResolver, ClientConfig, create_client
    from a2a.types import Message, Part, Role, SendMessageRequest, TaskState
    from google.protobuf.json_format import MessageToDict
    t0 = time.time()
    out = {"agent": agent.name, "status": "error", "answer": "", "quotes": [], "tokens": 0}
    own = http is None
    http = http or httpx.AsyncClient(timeout=httpx.Timeout(TIMEOUT, connect=10))
    try:
        http.headers.update(headers_for(agent))
        card = await A2ACardResolver(http, agent.url).get_agent_card()
        client = await create_client(card, client_config=ClientConfig(httpx_client=http, streaming=True))
        msg = Message(message_id=uuid.uuid4().hex, role=Role.ROLE_USER, parts=[Part(text=text)])
        final, note = None, ""

        async def run():
            nonlocal final, note
            async for ev in client.send_message(SendMessageRequest(message=msg)):
                if ev.HasField("status_update"):
                    st = ev.status_update.status
                    final = st.state
                    note = " ".join(p.text for p in st.message.parts) if st.HasField("message") else note
                    if on_status and note:
                        on_status(note)
                elif ev.HasField("artifact_update"):
                    a = ev.artifact_update.artifact
                    if a.name == "answer":
                        out["answer"] = "\n".join(p.text for p in a.parts)
                    elif a.name == "quotes":
                        for p in a.parts:
                            if p.HasField("data"):
                                d = MessageToDict(p.data)
                                out["answer_status"] = d.get("status")
                                out["tokens"] = int(d.get("tokens") or 0)
                                out["quotes"] = [{**q, "page": int(q["page"]) if q.get("page") is not None else None}
                                                 for q in d.get("quotes") or [] if q.get("quote")]
        await asyncio.wait_for(run(), TIMEOUT)
        if final == TaskState.TASK_STATE_COMPLETED:
            out["status"] = out.get("answer_status") or ("answered" if out["quotes"] else "unsure")
        else:
            out["error"] = f"task ended {TaskState.Name(final) if final is not None else 'without a state'}: {note}"
    except asyncio.TimeoutError:
        out["error"] = f"no answer in {TIMEOUT:.0f} s"
    except Exception as err:   # noqa: BLE001  (an agent down or refusing must not stop the caller)
        out["error"] = f"{type(err).__name__}: {err}"
    finally:
        if own:
            await http.aclose()
    out["seconds"] = round(time.time() - t0, 1)
    return out


def ask_all(agents: list[Agent], text: str) -> list[dict]:
    """The same question to every agent at once (their tasks wait in each agent's own queue).
    Blocking; safe to call from a worker thread."""
    async def go():
        return await asyncio.gather(*(ask_async(a, text) for a in agents))
    return asyncio.run(go())
