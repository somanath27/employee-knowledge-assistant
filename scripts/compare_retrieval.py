"""Show, side by side, what each retrieval stage contributes. No LLM needed."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.logging_setup import setup_logging  # noqa: E402
from app.reranker import Reranker  # noqa: E402
from app.retrieval import HybridRetriever, ScoredChunk  # noqa: E402
from app.vectorstore import load_vectorstore  # noqa: E402

DEFAULT_QUERIES = [
    ("Can I save my unused vacation days for next year?", "Leave_Policy.pdf"),
    ("What is HelixDesk?", "Company_FAQ.txt"),
    ("Who approves an expense claim of 60,000 rupees?", "Travel_and_Expense_Policy.docx"),
]
SHOW = 5
COLUMN = 34


def short(chunk: ScoredChunk, score: float | None, expected: str) -> str:
    mark = "*" if chunk.document.metadata["source"] == expected else " "
    name = chunk.chunk_id.replace(".pdf", "").replace(".docx", "").replace(".txt", "").replace(".md", "")
    value = "" if score is None else f" {score:.2f}"
    return f"{mark}{name[: COLUMN - 7]}{value}".ljust(COLUMN)


def compare(retriever: HybridRetriever, reranker: Reranker, query: str, expected: str, candidate_k: int) -> None:
    vector = retriever.vector_search(query, candidate_k)
    keyword = retriever.keyword_search(query, candidate_k)
    hybrid = retriever.retrieve(query, "hybrid", candidate_k)
    reranked = reranker.rerank(query, list(hybrid), SHOW)

    columns = [
        ("VECTOR (cosine)", [(c, c.vector_score) for c in vector]),
        ("BM25 (score)", [(c, c.bm25_score) for c in keyword]),
        ("HYBRID (fused)", [(c, c.fused_score * 100) for c in hybrid]),
        ("HYBRID + RERANK (logit)", [(c, c.rerank_score) for c in reranked]),
    ]
    print(f"\nQ: {query}   (* = chunk from {expected})")
    print("".join(title.ljust(COLUMN) for title, _ in columns))
    for row in range(SHOW):
        cells = [short(*items[row], expected) if row < len(items) else "".ljust(COLUMN) for _, items in columns]
        print("".join(cells))
    hits = [sum(c.document.metadata["source"] == expected for c, _ in items[:SHOW]) for _, items in columns]
    print("".join(f"  -> {h}/{SHOW} from {expected.split('.')[0][:14]}".ljust(COLUMN) for h in hits))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="?", help="a question to compare (default: three built-in examples)")
    parser.add_argument("--expect", default="", help="file name that should be retrieved for your question")
    args = parser.parse_args()

    setup_logging(level="WARNING")
    settings = get_settings()
    store = load_vectorstore(settings)
    if store is None:
        print("The index is empty: run `python -m app.ingest` first.", file=sys.stderr)
        return 1
    retriever = HybridRetriever(store, settings)
    reranker = Reranker(settings.reranker_model)

    queries = [(args.query, args.expect)] if args.query else DEFAULT_QUERIES
    for query, expected in queries:
        compare(retriever, reranker, query, expected, settings.candidate_k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
