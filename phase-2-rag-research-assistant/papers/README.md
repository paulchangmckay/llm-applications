# papers/

Put the research-paper PDFs here. The PDFs themselves are not committed to git, because this repo is public. Only this README is.

## Naming

Name each file like this:

    <arxiv-id>v<version>_<short-description>.pdf

Example: `2601.00183v2_cms-exotic-higgs-to-AA-diphoton.pdf`

`ingest.py` reads the text before the first `_` and drops the version, so this file becomes paper `2601.00183`. The sources in answers and the eval questions use that ID.

## Current papers

| ID | Topic |
|---|---|
| 2601.00183 | CMS search for exotic Higgs decays to two light particles, each decaying to photons |
| 2601.00597 | DarkSide liquid argon ionization model |
| 2601.01284 | Electron identification with machine learning in the MPD experiment |
| 2601.01503 | BESIII branching fractions of Lambda_c+ hadronic decays |

## After you add or change a PDF

1. Run `python -m pipeline.ingest` to rebuild the index.
2. To score a new paper, add its ID prefix to `PAPER_BY_PREFIX` in `evaluation/evaluate.py` and write questions for it in `evaluation/rag_eval_questions.md`.
