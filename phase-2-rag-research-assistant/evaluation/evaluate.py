"""Score retrieval: for each question, did the right paper and page come back?"""

import re
import sys
from collections import defaultdict
from pathlib import Path

from pipeline.embed import embed_texts
from answering.retrieve import load_index, load_meta, top_k
from audit import log_eval_safely, snapshot

QUESTIONS_FILE = Path(__file__).parent / "rag_eval_questions.md"
PAPER_BY_PREFIX = {
    "cms": "2601.00183",
    "ds": "2601.00597",
    "mpd": "2601.01284",
    "bes": "2601.01503",
}
KS = (1, 3, 5, 10)
HEADER = re.compile(r"^\*\*([a-z]+-\d+)\*\* \((.+)\)\s*$")


def parse_questions(text: str) -> list[dict]:
    questions: list[dict] = []
    current = None
    for line in text.splitlines():
        match = HEADER.match(line)
        if match:
            question_id, meta = match.groups()
            parts = [p.strip() for p in meta.split(",")]
            current = {
                "id": question_id,
                "type": parts[0],
                "pages": [int(n) for n in re.findall(r"\d+", ",".join(parts[1:]))],
                "paper": PAPER_BY_PREFIX.get(question_id.split("-")[0]),
                "question": "",
                "answer": "",
            }
            questions.append(current)
        elif current is not None and line.startswith("Q: "):
            current["question"] = line[3:].strip()
        elif current is not None and line.startswith("A: "):
            current["answer"] = line[3:].strip()
    return questions


def is_scored(question: dict) -> bool:
    """Only questions with a gold paper and gold pages can be scored for retrieval."""
    return bool(question["pages"]) and question["paper"] is not None


def first_hit_rank(hits: list[dict], paper: str, pages: list[int]) -> int | None:
    for rank, hit in enumerate(hits, start=1):
        if hit["paper"] == paper and hit["page"] in pages:
            return rank
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mrr(ranks: list[int | None]) -> float:
    if not ranks:
        return 0.0
    return sum(1 / r for r in ranks if r) / len(ranks)


def report_row(label: str, ranks: list[int | None]) -> str:
    recalls = "".join(f"{recall_at_k(ranks, k):7.2f}" for k in KS)
    return f"{label:<16}{len(ranks):4d}{recalls}{mrr(ranks):8.2f}"


def build_eval_log(scored: list[dict], ranks: list[int | None], meta: dict) -> tuple[dict, list[dict]]:
    """Shape one evaluation for the audit log."""
    summary = {
        **snapshot(meta),
        "n_questions": len(scored),
        "recall_at_1": recall_at_k(ranks, 1),
        "recall_at_3": recall_at_k(ranks, 3),
        "recall_at_5": recall_at_k(ranks, 5),
        "recall_at_10": recall_at_k(ranks, 10),
        "mrr": mrr(ranks),
    }
    results = [
        {"question_id": q["id"], "question_type": q["type"], "rank": r}
        for q, r in zip(scored, ranks)
    ]
    return summary, results


def main() -> int:
    questions = parse_questions(QUESTIONS_FILE.read_text())
    scored = [q for q in questions if is_scored(q)]

    try:
        matrix, chunks = load_index()
    except FileNotFoundError:
        print("Index not found. Run ingest.py first.", file=sys.stderr)
        return 1

    present = {(c["paper"], c["page"]) for c in chunks}
    for q in scored:
        for page in q["pages"]:
            if (q["paper"], page) not in present:
                print(f"WARN {q['id']}: gold page {page} has no chunks in the index")

    vectors = embed_texts([q["question"] for q in scored])

    ranks_by_type: dict[str, list[int | None]] = defaultdict(list)
    all_ranks: list[int | None] = []
    misses = []
    for q, vector in zip(scored, vectors):
        hits = top_k(vector, matrix, chunks, max(KS))
        rank = first_hit_rank(hits, q["paper"], q["pages"])
        all_ranks.append(rank)
        ranks_by_type[q["type"]].append(rank)
        if rank is None or rank > 5:
            top = ", ".join(f"{h['paper']} p.{h['page']}" for h in hits[:3])
            misses.append(f"  {q['id']}: wanted {q['paper']} p.{q['pages']}; got {top}")

    print(f"{len(chunks)} chunks in index; {len(scored)} questions scored\n")
    print(f"{'type':<16}{'n':>4}" + "".join(f"{'R@' + str(k):>7}" for k in KS) + f"{'MRR':>8}")
    print(report_row("ALL", all_ranks))
    for kind in sorted(ranks_by_type):
        print(report_row(kind, ranks_by_type[kind]))
    print(f"\nNot in top 5 ({len(misses)}):")
    print("\n".join(misses) or "  none")

    summary, results = build_eval_log(scored, all_ranks, load_meta())
    eval_id = log_eval_safely(summary, results)
    if eval_id:
        print(f"audit: eval {eval_id[:8]}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
