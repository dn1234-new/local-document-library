"""A one-page dashboard of the trace log (#9), as a single HTML file that needs no internet.

    python src/dashboard.py              # writes logs/dashboard.html (open it in a browser)
    python src/dashboard.py --days 7     # only the last 7 days

The chat server also serves it, freshly built, at http://localhost:8000/dashboard.
All numbers come from doctor.analyse(), so the page and `python src/doctor.py` always agree.
"""
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import doctor  # noqa: E402
import tracer  # noqa: E402

OUT = tracer.ROOT / "logs" / "dashboard.html"

CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a64;--card:#fff;--line:#e4e1d8;--bar:#3b6ea5;--warn:#b5562b;--ok:#3d7a4a}
@media (prefers-color-scheme:dark){:root{--bg:#1b1b19;--fg:#ecebe6;--muted:#a3a198;--card:#252522;--line:#3a3934;--bar:#6f9fd4;--warn:#e08a5e;--ok:#78b585}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.45 -apple-system,system-ui,sans-serif}
main{max-width:1000px;margin:0 auto;padding:24px 16px}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px}
.muted{color:var(--muted)}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:16px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px}.tile b{display:block;font-size:22px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 14px;margin-bottom:8px}
.lvl{font-size:12px;text-transform:uppercase;letter-spacing:.04em;color:var(--warn);font-weight:600}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}th{font-size:13px;color:var(--muted);font-weight:600}
.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.bar{height:10px;background:var(--bar);border-radius:3px;min-width:2px}
code{font-size:12px;color:var(--muted)}.wrap{overflow-x:auto}
"""


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def tile(label: str, value) -> str:
    return f'<div class="tile"><span class="muted">{esc(label)}</span><b>{esc(value)}</b></div>'


def render(a: dict) -> str:
    head = f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>RAG traces</title><style>{CSS}</style></head><body><main>"
    if not a["traces"]:
        return head + f"<h1>RAG traces</h1><p class='muted'>No traces yet in {esc(tracer.TRACE_FILE)}.</p></main></body></html>"
    n = a["traces"]
    st = a["by_status"]
    parts = [head, "<h1>RAG traces</h1>",
             f"<div class='muted'>{n} questions, {esc(a['from'])} to {esc(a['to'])} &middot; by source: "
             + ", ".join(f"{esc(k)} {v}" for k, v in a["by_source"].items()) + "</div>",
             "<div class='tiles'>",
             tile("answered", f"{st.get('answered', 0)} ({round(100 * st.get('answered', 0) / n)}%)"),
             tile("asked for a detail", st.get("clarify", 0)),
             tile("declined", st.get("unsure", 0)),
             tile("errors", st.get("error", 0)),
             tile("median answer time", f"{a['answer_ms']['median'] / 1000:.1f} s"),
             tile("slowest 5%", f"{a['answer_ms']['p95'] / 1000:.1f} s"),
             tile("tokens / question", f"{a['tokens']['median']:g}"),
             ]
    if a.get("search_all_rate") is not None:
        parts.append(tile("searched all collections", f"{round(100 * a['search_all_rate'])}%"))
    parts.append("</div><h2>Findings</h2>")
    if not a["findings"]:
        parts.append("<p class='muted'>Nothing above the thresholds in src/doctor.py.</p>")
    for f in a["findings"]:
        ex = ", ".join(f["examples"])
        parts.append(f"<div class='card'><div class='lvl'>{esc(f['level'])}</div><div><b>{esc(f['title'])}</b></div>"
                     f"<div class='muted'>Based on {esc(f['evidence'])}{' &middot; examples: ' + esc(ex) if ex else ''}</div>"
                     + (f"<div><code>{esc(f['code'])}</code></div>" if f["code"] else "")
                     + (f"<div>{esc(f['idea'])}</div>" if f["idea"] else "") + "</div>")
    top = max([s["share_of_time"] for s in a["steps"]] + [0.001])
    parts.append("<h2>Where the time goes</h2><p class='muted'>Own time of each step (nested steps subtracted). "
                 "'Slowest in' counts the answers where this step took the most time: the critical path.</p>"
                 "<div class='wrap'><table><tr><th>step</th><th>share of time</th><th class='n'>median</th>"
                 "<th class='n'>p95</th><th class='n'>slowest in</th><th>code</th></tr>")
    for s in a["steps"]:
        w = round(100 * s["share_of_time"] / top)
        parts.append(f"<tr><td>{esc(s['step'])}</td><td><div class='bar' style='width:{w}%'></div>"
                     f"<span class='muted'>{round(100 * s['share_of_time'])}%</span></td>"
                     f"<td class='n'>{s['median_ms']} ms</td><td class='n'>{s['p95_ms']} ms</td>"
                     f"<td class='n'>{s['critical_in']}</td><td><code>{esc(s['code'])}</code></td></tr>")
    parts.append("</table></div>")
    parts.append("<h2>By collection</h2><div class='wrap'><table><tr><th>collection</th><th class='n'>questions</th>"
                 "<th class='n'>answered</th><th class='n'>detail asked</th><th class='n'>declined</th>"
                 "<th class='n'>errors</th><th class='n'>rewrites</th></tr>")
    for c, v in a["collections"].items():
        parts.append(f"<tr><td>{esc(c)}</td>" + "".join(f"<td class='n'>{v.get(k, 0)}</td>" for k in
                     ("questions", "answered", "clarify", "unsure", "error", "rewrites")) + "</tr>")
    parts.append("</table></div>")
    if a["tokens"]["by_stage"]:
        parts.append("<h2>Tokens by stage</h2><div class='wrap'><table><tr><th>stage</th><th class='n'>calls</th>"
                     "<th class='n'>input</th><th class='n'>output</th></tr>")
        for k, v in a["tokens"]["by_stage"].items():
            parts.append(f"<tr><td>{esc(k)}</td><td class='n'>{v['calls']}</td><td class='n'>{v['input']}</td><td class='n'>{v['output']}</td></tr>")
        parts.append("</table></div>")
    if a["errors"]:
        parts.append("<h2>Errors</h2><div class='wrap'><table><tr><th class='n'>count</th><th>step</th><th>error</th></tr>")
        parts += [f"<tr><td class='n'>{e['count']}</td><td>{esc(e['step'])}</td><td>{esc(e['error'])}</td></tr>" for e in a["errors"]]
        parts.append("</table></div>")
    parts.append("<h2>Slowest questions</h2><p class='muted'>Open one with <code>python src/trace_show.py &lt;id&gt;</code>.</p>"
                 "<div class='wrap'><table><tr><th>id</th><th class='n'>time</th><th>question</th></tr>")
    parts += [f"<tr><td><code>{esc(s['id'])}</code></td><td class='n'>{s['ms'] / 1000:.1f} s</td><td>{esc(s['question'])}</td></tr>" for s in a["slowest"]]
    parts.append("</table></div>")
    if a["declined"]:
        parts.append("<h2>Declined questions</h2><p class='muted'>Either the documents lack the answer, or the right sentence was missed.</p>"
                     "<div class='wrap'><table><tr><th>id</th><th>collection</th><th>why</th><th>question</th></tr>")
        parts += [f"<tr><td><code>{esc(d['id'])}</code></td><td>{esc(d['collection'])}</td><td>{esc(d['why'])}</td><td>{esc(d['question'])}</td></tr>"
                  for d in a["declined"]]
        parts.append("</table></div>")
    parts.append("</main></body></html>")
    return "".join(parts)


def build(days: float | None = None) -> str:
    return render(doctor.analyse(doctor.load(days)))


def main(args: list[str]) -> None:
    days = float(args[args.index("--days") + 1]) if "--days" in args else None
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build(days), encoding="utf-8")
    print(f"Wrote {OUT}  (open it in a browser)")


if __name__ == "__main__":
    main(sys.argv[1:])
