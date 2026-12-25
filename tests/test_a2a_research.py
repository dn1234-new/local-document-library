"""Offline check of research delegated to library agents over A2A (step B: src/research.py with
agents, src/a2a_remote.py, the "quotes" artifact of src/a2a_agent.py). A real server runs on a
local port with a fake answer pipeline; the planner, analyst, writer and checker are fakes too.
No Ollama needed; skipped when a2a-sdk is not installed.

    python tests/test_a2a_research.py
"""
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ["RAG_A2A"] = "1"
os.environ["RAG_API_KEY"] = "research-test-key"
os.environ["RAG_TRACE"] = "0"
os.environ["RAG_WARMUP"] = "0"
os.environ["RAG_A2A_AGENT_TIMEOUT"] = "20"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


PORT, DEAD = free_port(), free_port()   # nothing listens on DEAD
os.environ["RAG_A2A_URL"] = f"http://127.0.0.1:{PORT}/a2a"   # the address the agent card gives
failed = 0


def check(name, ok, detail=""):
    global failed
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({str(detail)[:400]})" if not ok and detail else ""))
    failed += not ok


try:
    import a2a  # noqa: F401
    import uvicorn
except ImportError as err:
    print(f"SKIP  A2A research checks: {err} (pip install -e '.[a2a,chat,dev]')")
    sys.exit(0)

import a2a_remote  # noqa: E402
import research  # noqa: E402
import server  # noqa: E402

research.RUN_DIR = Path(tempfile.mkdtemp())
QUOTES = {
    "How are refunds paid?": [{"quote": "Refunds are paid within 5 days of the request.", "file": "gym.pdf", "page": 2}],
    "How are classes cancelled?": [{"quote": "A member may cancel a class up to 2 hours before it starts.",
                                    "file": "gym.pdf", "page": 3},
                                   {"quote": "Refunds are paid within 5 days of the request.", "file": "gym.pdf", "page": 2}],
}
asked = []


def fake_respond(messages, collection=None, user=None):
    q = messages[-1]["content"]
    asked.append(q)
    quotes = QUOTES.get(q, [])
    status = "answered" if quotes else "unsure"
    return (f"Answer to {q}" if quotes else "I could not find an answer."), \
        {"status": status, "tokens": 120, "quotes": quotes}


server.respond = fake_respond
server.get_library = lambda: None
server.start_watcher = lambda: None

cfg = uvicorn.Config(server.app, host="127.0.0.1", port=PORT, log_level="warning")
srv = uvicorn.Server(cfg)
threading.Thread(target=srv.run, daemon=True).start()
for _ in range(100):
    if srv.started:
        break
    time.sleep(0.1)

URL = f"http://127.0.0.1:{PORT}"
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ["no_proxy"] = os.environ["NO_PROXY"]

# ---------- one agent, one question ----------
got = a2a_remote.ask_all([a2a_remote.Agent(URL, "research-test-key")], "How are classes cancelled?")[0]
check("an agent's task returns its status and quotes as data", got["status"] == "answered" and
      [q["page"] for q in got["quotes"]] == [3, 2] and got["tokens"] == 120, got)
bad = a2a_remote.ask_all([a2a_remote.Agent(URL, "wrong-key")], "How are refunds paid?")[0]
check("a wrong API key is an error for that agent, not a crash", bad["status"] == "error" and bad.get("error"), bad)
check("parse_agents reads URL#as=email", [(a.url, a.as_email) for a in a2a_remote.parse_agents(
    f"{URL}/, {URL}#as=localuser@localhost")] == [(URL, ""), (URL, "localuser@localhost")])

# ---------- research over two agents, one of them down ----------
research.plan = lambda question, about, n: {"simple": False, "reply": "",
                                            "questions": ["How are refunds paid?", "How are classes cancelled?",
                                                          "What does a locker cost?"]}
research.analyze = lambda question, quotes: {"agree": [], "conflict": [], "gaps": []}
research.write = lambda question, quotes, conflicts: [{"heading": "Rules", "sentences": [
    {"text": q["quote"], "quotes": [q["id"]]} for q in quotes]}]
research.check = lambda sections, quotes: {"sections": sections, "dropped": []}
agents = [a2a_remote.Agent(URL, "research-test-key"), a2a_remote.Agent(f"http://127.0.0.1:{DEAD}", "research-test-key")]
lines = []
state = research.run(None, "What are the gym's rules?", depth="standard", agents=agents, progress=lines.append)
check("every part was asked of the live agent", sorted(set(asked)) == sorted(
    ["How are refunds paid?", "How are classes cancelled?", "What does a locker cost?"]), asked)
check("the quotes are merged, the same quote kept once", len(state["quotes"]) == 2, state["quotes"])
check("the report is written from them", state["status"] == "done" and "Refunds are paid within 5 days" in state["report"],
      state["report"][:500])
check("a part no agent answers is listed as not found", "What does a locker cost?" in state["report"].split("Not found")[-1])
check("the agent that is down is listed, and the run went on",
      "Agents that did not answer" in state["report"] and f"127.0.0.1:{DEAD}" in state["report"], state["report"][-600:])
check("the agents' tokens are counted", state.get("agent_tokens") == 120 * 3 and "more tokens in the agents" in state["report"],
      state.get("agent_tokens"))
check("progress names each agent's result", any("error" in x and str(DEAD) in x for x in lines), lines)
check("no web search in agent mode", state["steps"]["web"].get("off") is True)
check("the queue turns were all given back", server._queue.busy == 0, server._queue.busy)

srv.should_exit = True
print("\nall passed" if not failed else f"\n{failed} FAILED")
sys.exit(1 if failed else 0)
