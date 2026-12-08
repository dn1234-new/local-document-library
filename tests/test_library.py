"""Offline checks for several collections and routing (#6): src/library.py and its use.
No Ollama: a fake embedder and temporary folders.   python tests/test_library.py
"""
import json
import shutil
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import embedder  # noqa: E402
import ingest  # noqa: E402
import library  # noqa: E402
import picker  # noqa: E402
import rag  # noqa: E402
from config import ROUTE_MARGIN  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def fake_vec(text: str, dim: int = 256) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for w in text.lower().replace("?", " ").replace(".", " ").split():
        v[zlib.crc32(w.encode()) % dim] += 1.0
    v[0] += 0.01
    return v


embedder.embed_texts = lambda texts: [fake_vec(t) for t in texts]
rag.embed_query = fake_vec
rag.embed_texts = embedder.embed_texts
tmp = Path(tempfile.mkdtemp())
ingest.CACHE = tmp / "cache"
rag.CACHE = tmp / "cache"   # sentence vectors too: never mix fake vectors into the real caches
ingest.STORE_DIR = tmp / "store"
rag.ask = lambda prompt, stage="chat": '{"choice": 1, "query": ""}'   # no chat model offline

lib_dir = tmp / "collections"
texts = {
    "physics": "A zener diode regulates voltage. Semiconductors have holes and electrons. "
               "The forbidden energy band separates valence and conduction bands.",
    "investing": "The exit load is two percent within two years. Custodian fees are paid by the client. "
                 "The portfolio manager charges a fixed management fee.",
    "membership": "Membership costs 30 EUR. Basic members book one gym class weekly. "
                  "Premium members book any number of gym classes.",
}
for name, body in texts.items():
    (lib_dir / name).mkdir(parents=True)
    (lib_dir / name / f"{name}.txt").write_text("\n\n".join([body] * 3), encoding="utf-8")
(lib_dir / "membership" / "collection.json").write_text(json.dumps({
    "description": "Gym membership",
    "condition_groups": {"plan": {"Basic": ["basic"], "Premium": ["premium"]}}}), encoding="utf-8")
(lib_dir / "_drafts").mkdir()   # ignored: starts with "_"
(lib_dir / "_drafts" / "x.txt").write_text("draft", encoding="utf-8")

for kind in ("memory", "lancedb"):
    for mod in (rag, ingest):
        mod.STORE = kind
    print(f"\n-- store: {kind}")
    lib = library.open_library(str(lib_dir))
    check("three collections found, _drafts ignored", lib.names == ["investing", "membership", "physics"], str(lib.names))
    check("each collection keeps its own settings",
          lib.indexes["membership"].settings.get("condition_groups") and not lib.indexes["physics"].settings.get("condition_groups"))

    r = lib.route("What does a zener diode regulate?")
    check("physics question routed to physics", r["collection"] == "physics", str(r))
    r = lib.route("Who pays the custodian fees?")
    check("investing question routed to investing", r["collection"] == "investing", str(r))
    r = lib.route("@physics who pays the custodian fees?")
    check("@name overrides the scores", r["collection"] == "physics" and r["question"] == "who pays the custodian fees?", str(r))
    r = lib.route("Who pays the custodian fees?", collection="membership")
    check("collection= overrides the scores", r["collection"] == "membership")

    library.ROUTE_MARGIN = 10.0   # force "unclear"
    r = lib.route("fee")
    check("unclear question searches all collections", r["collection"] == library.ALL and r["how"] == "all", str(r))
    res = lib.answer("Who pays the custodian fees?")
    check("searching all asks no question and answers", res["status"] == "answered"
          and res["collection"] == library.ALL, f"{res['status']} {res.get('collection')}")
    check("the answer from all collections names its file",
          res["evidence"] and res["evidence"][0]["file"] == "investing.txt", str(res.get("evidence", [])[:1]))
    allix = lib.all_index
    check("the all-index holds every collection's chunks",
          len(allix.chunks) == sum(len(ix.chunks) for ix in lib.indexes.values()) and allix.store is None)
    check("the all-index vectors line up with its chunks", allix.vectors.shape[0] == len(allix.chunks))
    check("a collection's groups apply only to its own files in the all-index",
          allix.settings["group_files"].get("plan") == {"membership.txt"}, str(allix.settings["group_files"]))
    check("descriptions are merged", "Gym membership" in allix.settings["description"])
    lib.answer("What does a zener diode regulate?")
    check("searching all limits the groups to their files", picker.GROUP_FILES.get("plan") == {"membership.txt"})
    check("index_for an unclear question is the all-index", lib.index_for("fee") is allix)
    r = lib.route("fee", extra_context="investing please")
    check("a reply that names a collection still picks it, and is not added to the question",
          r["collection"] == "investing" and r["extra_context"] is None, str(r))
    r = lib.route("fee", extra_context="Basic")
    check("a reply that names no collection is kept as a detail", r["collection"] == library.ALL and r["extra_context"] == "Basic")
    r = lib.route("@physics fee")
    check("@name still overrides an unclear lead", r["collection"] == "physics")
    library.ROUTE_MARGIN = ROUTE_MARGIN

    res = lib.answer("What does a zener diode regulate?")
    check("answer carries its collection", res.get("collection") == "physics")
    lib.answer("Basic members joining fee?", collection="membership")
    check("answering in membership loads its condition groups", "plan" in picker.CONDITION_GROUPS)
    lib.answer("What does a zener diode regulate?", collection="physics")
    check("answering in physics clears them again", "plan" not in picker.CONDITION_GROUPS)

    single = library.open_library(str(lib_dir / "physics"))
    check("a folder with documents in it is one collection", single.names == ["physics"])
    check("one collection: no routing needed", single.route("anything")["how"] == "only")

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
