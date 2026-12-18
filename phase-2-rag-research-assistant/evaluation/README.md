# evaluation/

Measures how well retrieval finds the right page. Retrieval only: it does not call the Gemini API and does not judge whether answers are true.

## Run it

From the Phase 2 folder (build the index first):

    python -m evaluation.evaluate

## What it does

1. Reads `rag_eval_questions.md` (56 questions).
2. Scores the 46 questions that list gold pages. The other 10 are not scored for retrieval: 4 unanswerable questions and 6 cross-document questions have no gold page.
3. Embeds each question, finds the top 10 chunks, and checks whether any is from the right paper on a listed page.
4. Prints a table by question type, then lists the questions with no hit in the top 5.

## Reading the table

- **n:** how many questions of that type.
- **R@k (recall at k):** the share of questions where a right chunk appears in the top k. R@5 of 0.59 means 59% of questions had a right chunk in the top 5.
- **MRR:** the average of 1 divided by the rank of the first right chunk. 1.0 means always first, 0 means never found. It rewards ranking the right chunk higher.

## The question file

Each question looks like this:

    **cms-02** (conceptual, PDF page 4)
    Q: What makes an event "semi-merged"?
    A: One A decays into two separately reconstructed photons, ...

- The ID prefix names the paper: `cms`, `ds`, `mpd`, `bes`, or `x` for cross-document.
- Page numbers are PDF file positions, counting from 1.
- To list more than one right page, write `PDF page 4, 6`.
- If a gold page is wrong, you get a lower score for a reason that isn't retrieval. Check pages by hand with `pdftotext -f 4 -l 4 papers/<file>.pdf - | less`.

## Files

| File | Job |
|---|---|
| `evaluate.py` | Parses the questions, runs retrieval, computes recall@k and MRR |
| `rag_eval_questions.md` | The question set: type, gold pages, expected answer |
