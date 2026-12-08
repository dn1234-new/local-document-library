---
name: ask-documents
description: Answer a question from the user's own documents, quoting them word for word with file and page. Use for any question the indexed PDFs, notes or saved web pages might answer.
metadata:
  rag-action: ask_documents
---

# Ask the documents

Usage: `/ask-documents <question>` or `/ask-documents @<collection> <question>`

1. Search the documents for the question (the collection is chosen automatically unless named with `@`).
2. Give the answer as the document's own words, with file and page (or web address and fetch date).
3. If the documents answer differently depending on a detail, ask the user for that detail.
4. If the documents do not answer it, say "not found". Do not guess. Search the web only if the user agrees, and label it not verified.
