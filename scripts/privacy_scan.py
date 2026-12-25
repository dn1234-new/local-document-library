"""Fail if the repository contains personal paths, private document names or other terms you list.

    python scripts/privacy_scan.py                  # uses scripts/private_terms.txt if present
    python scripts/privacy_scan.py extra-term ...   # add terms on the command line

private_terms.txt is listed in .gitignore: put the names of your own documents, people and
folders there, one per line, so the scan can find them without publishing them.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALWAYS = [r"/Users/[^/\s]+", r"/home/[^/\s]+", r"C:\\Users\\", r"[\w.+-]+@[A-Za-z][\w-]*\.[\w.]+"]
SKIP_DIRS = {".git", ".venv", "__pycache__", "fixtures"}
TEXT = {".py", ".md", ".json", ".toml", ".yml", ".yaml", ".txt", ".html", ".cfg"}

terms_file = ROOT / "scripts" / "private_terms.txt"
terms = [t.strip() for t in terms_file.read_text().splitlines() if t.strip()] if terms_file.exists() else []
terms += sys.argv[1:]
patterns = [re.compile(p) for p in ALWAYS] + [re.compile(re.escape(t), re.I) for t in terms]

hits = 0
for path in ROOT.rglob("*"):
    if not path.is_file() or path.suffix not in TEXT or SKIP_DIRS & set(path.parts) or path in (terms_file, Path(__file__).resolve()):
        continue
    for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        for p in patterns:
            if p.search(line) and not ("noreply@" in line or "@example." in line):
                hits += 1
                print(f"{path.relative_to(ROOT)}:{n}: {line.strip()[:120]}")
                break
print(f"{hits} finding(s)")
sys.exit(1 if hits else 0)
