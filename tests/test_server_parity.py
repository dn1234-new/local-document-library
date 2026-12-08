"""Parity test for the chat server.

Starts src/server.py as a child process and sends every question through real HTTP
(POST /v1/chat/completions), then answers the same question directly in this process.
The HTTP reply must show the same answer text, file and page, or the same decline or
clarify. Any difference is a bug.

Usage (from the project root, Ollama running):
    python tests/test_server_parity.py data                               # tests/reviewed_questions.json
    python tests/test_server_parity.py data 0 tests/questions.json
    python tests/test_server_parity.py data 10                            # first 10 only
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("RAG_TRACE", "0")   # test runs do not fill logs/traces.jsonl
os.environ.setdefault("RAG_WARMUP", "0")   # parity runs compare answers only

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PORT = 8791


def post(messages):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps({"model": "document-search", "messages": messages}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


def check(result: dict, reply: str) -> str | None:
    """None when the reply matches the direct result, else a description of the difference."""
    import server
    if result["status"] == "answered":
        e = result["evidence"][0]
        for line in result["answer"].strip().splitlines():
            if line.strip() and ("> " + line) not in reply:
                return "answer text missing from reply"
        return None if f"**Source:** {server.where(e)}" in reply else "source differs"
    if result["status"] == "clarify":
        ok = reply.startswith(server.NEED_DETAIL) and result["clarifying_question"] in reply
        return None if ok else "clarify differs"
    return None if reply.startswith("I could not find an answer") else "decline differs"


def main() -> int:
    import rag
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_dir = str(Path(args[0] if args else ROOT / "data").resolve())
    limit = int(args[1]) if len(args) > 1 and int(args[1]) > 0 else None
    qfile = Path(args[2]) if len(args) > 2 else ROOT / "tests" / "reviewed_questions.json"
    questions = json.loads(qfile.read_text())[:limit]

    index = rag.open_collection(data_dir)
    env = {**os.environ, "RAG_DATA_DIR": data_dir, "RAG_PORT": str(PORT)}
    server = subprocess.Popen([sys.executable, os.environ.get("PARITY_SERVER_SCRIPT", str(ROOT / "src" / "server.py"))], env=env, cwd=str(ROOT),
                              stderr=subprocess.PIPE, text=True)
    try:
        for _ in range(240):  # wait until it answers
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=2)
                break
            except OSError:
                if server.poll() is not None:
                    print("Server stopped:", server.stderr.read())
                    return 1
                time.sleep(1)
        bad = 0
        for i, q in enumerate(questions, 1):
            text = q["question"]
            problem = check(rag.answer_question(index, text), post([{"role": "user", "content": text}]))
            bad += bool(problem)
            print(f"[{i}/{len(questions)}] {'same' if not problem else 'DIFFERENT: ' + problem}  {text[:70]}")
        print(f"\nMismatches: {bad} of {len(questions)}" + ("  -> PASS" if not bad else "  -> FAIL"))
        return bad
    finally:
        server.terminate()


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
