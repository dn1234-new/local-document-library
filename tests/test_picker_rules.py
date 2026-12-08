"""Offline checks of two picker rules. Needs no Ollama and no documents.

1. A line ending in "?" is rejected as a question, except a short label followed by a
   question, which is how pypdf reads a two-column table row:
       "Extensibility Can new features be added?"
2. "How much" asks for money only when the question is about money.

Usage (from the project root):
    python tests/test_picker_rules.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from picker import QUESTION, check, expected_type, structural_issue  # noqa: E402

failures = []


def expect(name, got, want):
    ok = got == want
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {got!r}" + ("" if ok else f" (wanted {want!r})"))
    if not ok:
        failures.append(name)


# Rule 1: questions are rejected, labelled table rows are kept.
for unit in ["What is the joining fee?", "Can I apply twice?", "6.1 What Is an Operating System?",
             "Who Must File?", "Q3. Can I pay by card?",
             "You may be wondering: How is the OS organized?",
             "How is one user or process protected from another?"]:
    expect(f"question rejected: {unit}", structural_issue(unit), QUESTION)
for unit in ["Extensibility Can new features be added?",
             "Auditing Can actions and processes be reconstructed?",
             "Table | Property: Auditing; Question: Can actions and processes be reconstructed?"]:
    expect(f"labelled row kept: {unit}", structural_issue(unit), None)
expect("labelled row answers 'which' question",
       check("Which design consideration asks whether new features can be added?",
             "Extensibility Can new features be added?"), [])

# Rule 2: money vs quantity.
for q in ["How much does a monthly plan cost?", "How much do I pay for membership?",
          "How much is the fee?", "What is the joining fee?"]:
    expect(f"money: {q}", expected_type(q), "amount")
for q in ["How much memory do 64 TLB entries cover?", "How much storage does the plan include?"]:
    expect(f"quantity: {q}", expected_type(q), "number")
expect("quantity answer accepted",
       check("How much memory do 64 TLB entries cover?",
             "TLBs have not kept up with memory sizes; 64 entries provide 256 KB coverage."), [])
expect("money question still needs a currency",
       any("currency" in r for r in check("How much does a monthly plan cost?",
                                           "The monthly plan includes 20 classes.")), True)

# Rule 3: "what share of the cost" asks for a part, not a price or a number.
expect("share question has no answer type", expected_type("What share of the cost of the trip must I pay?"), None)
expect("share answer accepted", check("What share of the cost of the trip must I pay?",
                                      "You must pay more than half the cost of the trip."), [])

print(f"\n{'All picker rule checks passed' if not failures else f'{len(failures)} FAILED'}")
sys.exit(1 if failures else 0)
