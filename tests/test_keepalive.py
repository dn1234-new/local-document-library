"""Offline check that keep-alive reaches Ollama (#9): a fake Ollama server records every request.
No real Ollama.   python tests/test_keepalive.py
"""
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ["RAG_KEEP_ALIVE"] = "1234"
os.environ["RAG_EMBED_NUM_CTX"] = "2000"
os.environ["RAG_CHAT_NUM_CTX"] = "7000"
os.environ.setdefault("RAG_TRACE", "0")

seen = []


class FakeOllama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        seen.append((self.path, body))
        if self.path == "/api/embed":
            n = len(body["input"]) if isinstance(body.get("input"), list) else 1
            out = {"model": body.get("model"), "embeddings": [[0.1, 0.2, 0.3]] * n}
        else:
            out = {"model": body.get("model"), "created_at": "2026-01-01T00:00:00Z",
                   "message": {"role": "assistant", "content": '{"choice": 1}'}, "done": True,
                   "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 1}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


srv = HTTPServer(("127.0.0.1", 0), FakeOllama)
threading.Thread(target=srv.serve_forever, daemon=True).start()

import config  # noqa: E402
config.OLLAMA_URL = f"http://127.0.0.1:{srv.server_port}"
import embedder  # noqa: E402
import rag  # noqa: E402
import warmup  # noqa: E402
for mod in (embedder, rag, warmup):
    mod.OLLAMA_URL = config.OLLAMA_URL

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


check("RAG_KEEP_ALIVE sets config.KEEP_ALIVE", config.KEEP_ALIVE == 1234)
embedder.embed_query("hello")
embedder.embed_texts(["a", "b"])
rag.ask("pick one", stage="pick")
paths = [p for p, _ in seen]
check("embedding requests reach the fake Ollama", "/api/embed" in paths, str(paths))
check("chat requests reach the fake Ollama", "/api/chat" in paths, str(paths))
check("every embedding request carries keep_alive", all(b.get("keep_alive") == 1234 for p, b in seen if p == "/api/embed"),
      str([b.get("keep_alive") for p, b in seen]))
check("every chat request carries keep_alive", all(b.get("keep_alive") == 1234 for p, b in seen if p == "/api/chat"),
      str([b.get("keep_alive") for p, b in seen]))

check("every embedding request carries the embedding window",
      all((b.get("options") or {}).get("num_ctx") == 2000 for p, b in seen if p == "/api/embed"),
      str([(b.get("options") or {}).get("num_ctx") for p, b in seen if p == "/api/embed"]))
check("every chat request carries the chat window",
      all((b.get("options") or {}).get("num_ctx") == 7000 for p, b in seen if p == "/api/chat"),
      str([(b.get("options") or {}).get("num_ctx") for p, b in seen if p == "/api/chat"]))

seen.clear()
r = warmup.warm(quiet=True)
expected = 3 if warmup.SELF_CORRECT and warmup.GRADE_MODEL else 2   # + the support checker (src/selfcheck.py)
check("warm-up loads every model it uses", all(isinstance(v, float) for v in r.values()) and len(r) == expected, str(r))
check("warm-up keeps them loaded too", seen and all(b.get("keep_alive") == 1234 for _, b in seen), str(seen))
chat = [b for p, b in seen if p == "/api/chat"]
check("warm-up asks for one token only", chat and (chat[0].get("options") or {}).get("num_predict") == 1, str(chat[:1]))
check("warm-up loads both models with the same windows as real questions (no reload later)",
      all((b.get("options") or {}).get("num_ctx") == (2000 if p == "/api/embed" else 7000) for p, b in seen), str(seen))

srv.shutdown()
srv.server_close()   # nothing listening any more: like Ollama not running
r = warmup.warm(quiet=True)
check("Ollama down: warm-up reports it and does not raise", all(str(v).startswith("failed") for v in r.values()), str(r))
warmup.WARMUP = False
check("RAG_WARMUP=0: the servers skip the warm-up", warmup.start_background() is None)

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
