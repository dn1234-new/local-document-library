"""Load check for multi-user mode (phase 2a), on the real models. Run on the Mac, with Ollama running
and nothing else on port 8010 (the normal server on 8000 may keep running):

    caffeinate -dims .venv/bin/python tests/check_load.py

It starts its own document server twice (port 8010, multi-user mode, the common library in
library/common/, which must hold the IRS publication: library/common/irs/p501.pdf), first answering
1 question at a time, then RAG_CONCURRENT (default: Ollama's parallel slots) at once. Each time:

  1. throughput: 4 users each ask 3 different IRS questions at the same moment (12 questions);
  2. cache: 4 other users ask the same 3 questions (the first asker pays, the rest should be cached).

Results go to logs/load_check.json: answers per minute, median and slowest wait per question,
whether answers kept their status (answered / not) between the two runs, and cache hits.
The test users get empty folders in library/users/, removed at the end.
"""
import json
import os
import secrets
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tenancy  # noqa: E402

PORT = 8010
KEY = secrets.token_hex(16)
QUESTIONS = [q["question"] for q in json.loads((ROOT / "tests" / "public" / "irs_dev_questions.json").read_text())]
USERS, PER_USER = 4, 3
OUT = ROOT / "logs" / "load_check.json"


def post(user: str, question: str) -> dict:
    body = json.dumps({"model": "document-search", "stream": False,
                       "messages": [{"role": "user", "content": question}]}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {KEY}", "x-openwebui-user-id": user,
        "x-openwebui-user-email": f"{user}@example.org"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        text = json.loads(r.read())["choices"][0]["message"]["content"]
    return {"user": user, "question": question, "seconds": round(time.time() - t, 2),
            "answered": not text.startswith(("I could not find", "Please wait", "Something went wrong"))}


def start_server(slots: int | None) -> subprocess.Popen:
    env = {**os.environ, "RAG_MULTIUSER": "1", "RAG_API_KEY": KEY, "RAG_PORT": str(PORT),
           "RAG_LIBRARY_DIR": str(tenancy.LIBRARY_DIR), "RAG_USER_RATE": "0", "RAG_WARMUP": "1"}
    env.pop("RAG_CONCURRENT", None)
    if slots:
        env["RAG_CONCURRENT"] = str(slots)
    log = open(ROOT / "logs" / f"load_server_{slots or 'auto'}.log", "w")
    p = subprocess.Popen([sys.executable, str(ROOT / "src" / "server.py")], env=env, stdout=log, stderr=log)
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/", timeout=2)
            break
        except Exception:
            if p.poll() is not None:
                raise SystemExit(f"server stopped; see {log.name}")
            time.sleep(1)
    post("warmup-user", "What is this document about?")   # models loaded before timing
    return p


def server_slots(slots: int | None) -> int:
    log = (ROOT / "logs" / f"load_server_{slots or 'auto'}.log").read_text()
    for line in log.splitlines():
        if "question(s) at once" in line:
            return int(line.split(";")[-1].split()[0])
    return slots or 0


def run(slots: int | None) -> dict:
    label = slots or "auto"
    print(f"\n=== server answering {label} question(s) at once ===", flush=True)
    p = start_server(slots)
    try:
        jobs = [(f"load-u{u}", QUESTIONS[u * PER_USER + i]) for i in range(PER_USER) for u in range(USERS)]
        t = time.time()
        with ThreadPoolExecutor(len(jobs)) as pool:
            results = list(pool.map(lambda j: post(*j), jobs))
        wall = time.time() - t
        waits = [r["seconds"] for r in results]
        print(f"{len(results)} questions in {wall:.0f} s = {len(results) / wall * 60:.1f} per minute; "
              f"median {statistics.median(waits):.1f} s, slowest {max(waits):.1f} s", flush=True)
        same = QUESTIONS[-3:]
        t = time.time()
        with ThreadPoolExecutor(1) as pool:   # the first user asks first, so the others can hit the cache
            first = list(pool.map(lambda q: post("cache-u0", q), same))
        with ThreadPoolExecutor(9) as pool:
            rest = list(pool.map(lambda j: post(*j), [(f"cache-u{u}", q) for u in (1, 2, 3) for q in same]))
        fast = sum(r["seconds"] < 1.0 for r in rest)
        print(f"cache: first asker {statistics.median([r['seconds'] for r in first]):.1f} s median; "
              f"{fast}/{len(rest)} repeats under 1 s", flush=True)
        return {"slots": server_slots(slots), "questions": len(results), "wall_seconds": round(wall, 1),
                "per_minute": round(len(results) / wall * 60, 2), "median_seconds": statistics.median(waits),
                "slowest_seconds": max(waits), "answered": sum(r["answered"] for r in results),
                "results": results, "cache_first": first, "cache_repeats": rest, "cache_fast": fast}
    finally:
        p.terminate()
        p.wait(timeout=30)


def main():
    if not any((tenancy.common_dir()).rglob("*.pdf")):
        raise SystemExit("Put the IRS publication in library/common/irs/ first: "
                         "mkdir -p library/common/irs && cp tests/public/p501.pdf library/common/irs/")
    (ROOT / "logs").mkdir(exist_ok=True)
    if not os.environ.get("RAG_CONCURRENT"):
        import workers
        if workers.model_slots() <= 1:
            raise SystemExit("Ollama answers one question at a time here (OLLAMA_NUM_PARALLEL is not set), "
                             "so there is nothing to compare. Set it, restart Ollama, then run this again:\n"
                             "  launchctl setenv OLLAMA_NUM_PARALLEL 2")
    before = set((tenancy.LIBRARY_DIR / "users").glob("*")) if (tenancy.LIBRARY_DIR / "users").is_dir() else set()
    try:
        one = run(1)
        many = run(None)
    finally:   # remove only the folders this check made
        for d in set((tenancy.LIBRARY_DIR / "users").glob("*")) - before:
            shutil.rmtree(d, ignore_errors=True)
    status_one = {r["question"]: r["answered"] for r in one["results"]}
    changed = [r["question"] for r in many["results"] if status_one.get(r["question"]) != r["answered"]]
    summary = {"one_at_a_time": {k: v for k, v in one.items() if not isinstance(v, list)},
               "several_at_once": {k: v for k, v in many.items() if not isinstance(v, list)},
               "speedup": round(many["per_minute"] / one["per_minute"], 2), "status_changed": changed}
    OUT.write_text(json.dumps({**summary, "runs": {"one": one, "many": many}}, indent=2))
    print(f"\nspeed-up {summary['speedup']}x; answers that changed status: {len(changed)}; written {OUT}")


if __name__ == "__main__":
    main()
