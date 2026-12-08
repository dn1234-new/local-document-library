# Public test documents and question sets

These let anyone reproduce the measured results in the README.

## Documents

- `p501.pdf` (included): IRS Publication 501 (2025), "Dependents, Standard Deduction, and Filing Information", Department of the Treasury, Internal Revenue Service. Works of the US federal government are generally not protected by copyright in the United States (17 U.S.C. 105). This is the exact copy the tests were run on. It carries printer's proof marks ("Draft Ok to Print"), so small details may differ from the current version on irs.gov. Use this copy to reproduce the results, and irs.gov for anything else.
- `openstax-intro-cs-ch6-operating-systems.pdf` (not included): Chapter 6, "Infrastructure Abstraction Layer: Operating Systems", from *Introduction to Computer Science*, OpenStax, Rice University, licensed CC BY-NC-SA 4.0. Access for free at openstax.org. Download the book PDF from openstax.org and make the chapter file with `python scripts/get_openstax_chapter.py <book.pdf> publictest/`.

## Setup

```bash
mkdir -p publictest
cp tests/public/p501.pdf tests/public/collection.json publictest/
python scripts/get_openstax_chapter.py ~/Downloads/<book>.pdf publictest/
python tests/test_generation.py publictest 0 tests/public/irs_dev_questions.json
```

`collection.json` holds the condition groups (filing status, age) for `p501.pdf` and a one-line "about" for each file.

## Question sets

Each question has an expected keyword and source file; `expected_keyword: null` means the documents do not answer it and the right result is "not found".

| File | Questions | Use |
|---|---|---|
| `irs_dev_questions.json` | 20 | Development: look at answers and fix the system |
| `public_dev_questions.json` | 25 (OpenStax) | Development |
| `irs_clarify_questions.json`, `irs_clarify2_questions.json` | 4 each | Questions that leave filing status or age open; the right result is a clarifying question. Check each by hand |
| `irs_heldout_questions.json`, `irs_heldout2_questions.json`, `public_heldout_questions.json` | 15 + 5, 15 + 5, 12 + 5 | Held out, each run once during development, so now used up |
| `mixed_heldout3_questions.json` | 12 IRS + 8 OpenStax + 5 not in either | Held out; run once, in written-answer mode |
| `negative_questions.json` | 16, none answerable | Commands, small talk and questions that only share words with the documents; every one should be declined. Written before the relevance check was tried on them |

A held-out set is only an honest test the first time it is run. If you change the system after seeing its results, write a fresh set.

Keyword scoring suits word-for-word answers better than written ones: a correct written answer can use different words from the expected keyword. `test_generation.py` flags those for review, and `tests/review.py` records a human ruling.
