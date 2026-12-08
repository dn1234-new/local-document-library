---
name: study-guide
description: Show or build a study guide for a project (a set of documents such as a textbook) - topics in order with key ideas, terms and quiz questions checked against the book. Use when the user wants to learn a document for an exam or interview.
metadata:
  rag-action: study_guide
---

# Study guide

Usage: `/study-guide <project>`

1. If the project already has a study guide, show its study path (topics in order, with progress if tracking is on) and where to read it.
2. If it has none, explain that building one uses the chat model and takes a while, and build it only after the user agrees.
3. To learn with quizzes, the user runs the tutor: `python src/tutor.py <project>`.
