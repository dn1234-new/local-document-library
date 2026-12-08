"""Offline checks for src/doctor.py and src/dashboard.py (#9) on made-up traces.
No Ollama, nothing outside a temporary folder.   python tests/test_doctor.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import dashboard  # noqa: E402
import doctor  # noqa: E402
import tracer  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def span(name, seq, depth, start, ms, **extra):
    return {"name": name, "seq": seq, "depth": depth, "start_ms": start, "ms": ms, "attrs": {}, **extra}


def trace(i, status="answered", collection="membership", pick_ms=1500, how="score", rewrites=0, picked=1):
    t = {"trace_id": f"t{i:03d}abcdef012345", "time": f"2026-12-05T15:{i:02d}:00", "source": "cli",
         "question": f"question {i}", "status": status, "collection": collection, "rewrites": rewrites,
         "spans": [span("route", 1, 0, 0, 60), span("embed_query", 2, 1, 1, 50),
                   span("retrieve", 3, 0, 61, 55), span("embed_query", 4, 1, 62, 50),
                   span("score_units", 5, 0, 120, 200), span("embed_query", 6, 1, 121, 50),
                   span("pick", 7, 0, 330, pick_ms, tokens={"input": 380, "output": 6})],
         "total_ms": 330 + pick_ms + 20, "route": {"how": how, "scores": {}},
         "tokens": {"total": 386, "by_stage": {"pick": {"calls": 1, "input": 380, "output": 6}}},
         "attempts": [{"picked": picked, "units_passed": 3}]}
    if status == "error":
        t.update(failed_step="pick", error="ConnectionError: Ollama is not running")
    return t


tmp = Path(tempfile.mkdtemp())
f = tmp / "traces.jsonl"
tracer.TRACE_FILE = f

# self time: nested steps are subtracted from their parent
own = doctor.self_times(trace(0)["spans"])
check("own time subtracts nested steps", own[0] == 10 and own[2] == 5 and own[4] == 150, str(own))

check("no traces: a clear message", "No traces" in doctor.report(doctor.analyse([])))
check("no traces: the dashboard still renders", "No traces yet" in dashboard.render(doctor.analyse([])))

few = doctor.analyse([trace(i) for i in range(3)])
check("too few traces: only an info finding", [x["level"] for x in few["findings"]] == ["info"])

rows = [trace(i) for i in range(20)]
rows += [trace(20, status="error"), trace(21, status="unsure", collection="tools", picked=0),
         trace(22, status="unsure", collection="tools", picked=0)]
rows += [trace(23 + i, collection="tools", how="all" if i < 2 else "score", rewrites=1) for i in range(5)]
f.write_text("\n".join(json.dumps(r) for r in rows) + "\nnot json\n", encoding="utf-8")
traces = doctor.load()
check("all good lines are read, a bad line skipped", len(traces) == 28, str(len(traces)))
a = doctor.analyse(traces)
levels = {x["level"] for x in a["findings"]}
check("pick is found as the bottleneck (critical path)",
      any(x["level"] == "bottleneck" and "'pick'" in x["title"] for x in a["findings"]), str(a["findings"][:1]))
check("the step table puts pick first", a["steps"][0]["step"] == "pick" and a["steps"][0]["critical_in"] == 28)
check("repeated embedding is found", "waste" in levels)
check("errors above 2% are found, with the failing step", "error" in levels and a["errors"][0]["step"] == "pick")
check("a collection that declines often is found", any(x["level"] == "quality" and "tools" in x["title"] for x in a["findings"]))
check("rewrites are counted per collection", a["collections"]["tools"]["rewrites"] == 5)
check("search-all rate is measured", a["search_all_rate"] == round(2 / 28, 3), str(a.get("search_all_rate")))
check("declined questions say why", a["declined"] and a["declined"][0]["why"] == "model said none answers")
check("every finding names its evidence", all(x["evidence"] for x in a["findings"]))
check("findings point at code", all(x["code"] for x in a["findings"] if x["level"] != "info"))
check("the slowest list is sorted", [s["ms"] for s in a["slowest"]] == sorted([s["ms"] for s in a["slowest"]], reverse=True))
check("errors are left out of the slowest list", all(s["id"] != "t020abcd" for s in a["slowest"]))
check("--source filters", len(doctor.load(source="chat")) == 0 and len(doctor.load(source="cli")) == 28)
text = doctor.report(a)
check("the text report has every section", all(w in text for w in ("FINDINGS", "TIME BY STEP", "BY COLLECTION", "ERRORS", "SLOWEST", "DECLINED")))
page = dashboard.render(a)
check("the dashboard has the findings and tables", all(w in page for w in ("Findings", "Where the time goes", "Declined questions")))
check("the dashboard needs no internet", "http://" not in page and "https://" not in page and "<script" not in page)
dashboard.OUT = tmp / "dashboard.html"
dashboard.main([])
check("dashboard.py writes its file", dashboard.OUT.exists() and dashboard.OUT.stat().st_size > 1000)
evil = trace(30)
evil["question"] = "<script>alert(1)</script>"
evil["status"] = "unsure"
check("questions are escaped in the page", "<script>" not in dashboard.render(doctor.analyse(rows + [evil])))

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
