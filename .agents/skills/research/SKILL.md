---
name: research
description: (Experimental) Research a broad question across the user's documents and write a short report with quoted sources. Use when one answer is not enough, for example comparing rules, tracing a topic through several chapters, or listing everything the documents say about a subject.
metadata:
  rag-action: research
---

# Research

Usage: `/research <question>`, `/research deep <question>`, `/research quick @<collection> <question>`,
`/research resume <run id>`, `/research list`

1. Plan: split the question into a few sub-questions (quick 2, standard 4, deep 6). A question that asks for one fact is answered directly.
2. Gather: search the documents for every sub-question, side by side, keeping only quotes with file and page.
3. Analyze: find where the quotes agree, where they differ, and what is missing; search once more for the gaps, then the web for gaps still open (the pages are added to the collection; `/library undo` removes them).
4. Write: a short report citing the quotes (Q1, Q2...) after each sentence.
5. Check: keep only sentences the cited quotes state. List the quotes at the end.
