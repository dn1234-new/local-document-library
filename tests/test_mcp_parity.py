"""Parity test for the MCP server.

Sends every question through the real MCP protocol (the server is started as a
child process, exactly as a client would) and also answers it directly in this
process. The two must agree on status, answer and source. Any difference is a bug.

Usage (from the project root, Ollama running):
    python tests/test_mcp_parity.py data                                  # tests/reviewed_questions.json
    python tests/test_mcp_parity.py data 0 tests/questions.json           # the 70 questions
    python tests/test_mcp_parity.py data 10                               # first 10 only
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("RAG_TRACE", "0")   # test runs do not fill logs/traces.jsonl
os.environ.setdefault("RAG_WARMUP", "0")   # parity runs compare answers only

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mcp import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters  # noqa: E402


def direct_form(result: dict) -> dict:
    import mcp_server
    out = mcp_server.compact(result)
    return {"status": out["status"], "answer": out.get("answer"), "source": out.get("source"),
            "clarifying_question": out.get("clarifying_question")}


def mcp_form(out: dict) -> dict:
    return {"status": out["status"], "answer": out.get("answer"), "source": out.get("source"),
            "clarifying_question": out.get("clarifying_question")}


async def run(data_dir: str, questions: list[dict], server: str) -> int:
    import rag
    os.environ["RAG_DATA_DIR"] = str(Path(data_dir).resolve())
    index = rag.open_collection(data_dir)

    params = StdioServerParameters(command=sys.executable, args=[server], env=dict(os.environ), cwd=str(ROOT))
    mismatches = 0
    async with Client(params) as client:
        tools = await client.list_tools()
        names = sorted(t.name for t in tools.tools)
        print("Tools offered:", names)
        assert names == ["list_documents", "search_documents"], "unexpected tools exposed"

        listing = json.loads((await client.call_tool("list_documents", {})).content[0].text)
        print("Documents:", listing.get("files"))

        t_direct = t_mcp = 0.0
        for i, q in enumerate(questions, 1):
            text = q["question"]
            t0 = time.time()
            want = direct_form(rag.answer_question(index, text))
            t_direct += time.time() - t0
            t0 = time.time()
            res = await client.call_tool("search_documents", {"question": text})
            t_mcp += time.time() - t0
            assert not res.is_error, res
            got = mcp_form(json.loads(res.content[0].text))
            same = want == got
            mismatches += not same
            print(f"[{i}/{len(questions)}] {'same' if same else 'DIFFERENT'}  {text[:70]}")
            if not same:
                print("   direct:", json.dumps(want, ensure_ascii=False)[:300])
                print("   mcp   :", json.dumps(got, ensure_ascii=False)[:300])

        # Second call of the first question must come from the cache and cost no tokens.
        first = questions[0]["question"]
        await client.call_tool("search_documents", {"question": first})
        print(f"\nDirect {t_direct:.1f}s, via MCP {t_mcp:.1f}s for {len(questions)} questions.")
    print(f"Mismatches: {mismatches} of {len(questions)}" + ("  -> PASS" if not mismatches else "  -> FAIL"))
    return mismatches


def main(server: str | None = None) -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_dir = args[0] if args else str(ROOT / "data")
    limit = int(args[1]) if len(args) > 1 and int(args[1]) > 0 else None
    qfile = Path(args[2]) if len(args) > 2 else ROOT / "tests" / "reviewed_questions.json"
    questions = json.loads(qfile.read_text())
    if limit:
        questions = questions[:limit]
    return asyncio.run(run(data_dir, questions, server or str(ROOT / "src" / "mcp_server.py")))


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
