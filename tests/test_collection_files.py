"""Offline checks for per-file sections in collection.json. No Ollama needed.

    python tests/test_collection_files.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import picker  # noqa: E402
from collection import validate  # noqa: E402

OLD = {"description": "Membership guides.",
       "condition_groups": {"plan": {"Basic": ["basic"], "Premium": ["premium"]}},
       "clarify": {"plan": "Basic or Premium?"}}
NEW = {"description": "Mixed documents.",
       "files": {"Guide.pdf": {"about": "Membership handbook, 2027 edition",
                               "condition_groups": {"plan": {"Basic": ["basic"], "Premium": ["premium"]}},
                               "clarify": {"plan": "Basic or Premium?"}},
                 "Physics.pdf": {"about": "Class 11 physics chapter on oscillations"}}}

failures = 0


def expect(label, got, want):
    global failures
    ok = got == want
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}" + ("" if ok else f"\n      got  {got!r}\n      want {want!r}"))


# 1. Old shape: groups apply to every file, exactly as before.
s = validate(OLD)
picker.configure(s)
expect("old shape: group applies to all files", s["group_files"], {"plan": None})
expect("old shape: no file sections", s["files"], {})
expect("old shape: clarify across two files",
       picker.needs_clarification("When is the renewal due?", [("Basic renewal is due May 1.", "A.pdf"),
                                                             ("Premium renewal is due Jan 5.", "B.pdf")]),
       "Basic or Premium?")
expect("old shape: plain strings still work",
       picker.needs_clarification("When is the renewal due?", ["Basic renewal is due May 1.", "Premium renewal is due Jan 5."]),
       "Basic or Premium?")

# 2. New shape: the group belongs to Guide.pdf only.
s = validate(NEW)
picker.configure(s)
expect("new shape: group scoped to its file", s["group_files"], {"plan": {"Guide.pdf"}})
expect("new shape: about lines kept", s["files"]["Physics.pdf"]["about"], "Class 11 physics chapter on oscillations")
expect("new shape: applies to own file", picker.applies("plan", "Guide.pdf"), True)
expect("new shape: not to another file", picker.applies("plan", "Physics.pdf"), False)
expect("new shape: no clarify when only another file mentions a value",
       picker.needs_clarification("When is it?", [("Basic classes start in March.", "Guide.pdf"),
                                                  ("In fall the leaves drop.", "Physics.pdf")]),
       None)
expect("new shape: clarify inside its own file",
       picker.needs_clarification("When is it?", [("Basic renewal is due May 1.", "Guide.pdf"),
                                                  ("Premium renewal is due Jan 5.", "Guide.pdf")]),
       "Basic or Premium?")
q_rej = picker.check("When is the premium renewal due?", "Basic renewal is due May 1.", "Guide.pdf")
expect("new shape: wrong value rejected in own file", any("plan" in r.lower() or "basic" in r.lower() for r in q_rej), True)
p_rej = picker.check("What happens in fall?", "In spring the pendulum swings.", "Physics.pdf")
expect("new shape: group ignored for another file", any("basic" in r.lower() for r in p_rej), False)

# 3. Same group, different values in two places is an error.
try:
    validate({"condition_groups": {"plan": {"Basic": ["basic"]}, },
              "files": {"X.pdf": {"condition_groups": {"plan": {"Premium": ["premium"]}}}}})
    expect("conflicting group raises", False, True)
except ValueError:
    expect("conflicting group raises", True, True)

# 4. Context line for rewrite / web query.
import rag  # noqa: E402


def fake_index(settings, files):
    idx = rag.Index.__new__(rag.Index)
    d = settings.get("description", "")
    idx.about = f"The documents are about: {d}\n" if d else ""
    idx.file_about = {n: sec["about"] for n, sec in settings.get("files", {}).items() if sec.get("about")}
    idx.chunks = [SimpleNamespace(metadata={"source_file": f}) for f in files]
    return idx


old = fake_index(validate(OLD), ["A.pdf", "B.pdf"])
expect("old shape: context is the description", old.about_for([0, 1]), "The documents are about: Membership guides.\n")
new = fake_index(validate(NEW), ["Physics.pdf", "Physics.pdf", "Guide.pdf", "Other.pdf"])
expect("new shape: closest files' about lines",
       new.about_for([0, 1, 2]),
       "The closest documents are:\n- Physics.pdf: Class 11 physics chapter on oscillations\n"
       "- Guide.pdf: Membership handbook, 2027 edition\n")
expect("new shape: falls back when no hit has a section", new.about_for([3]),
       "The documents are about: Mixed documents.\n")

print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
