"""Evaluate the assistant on data/eval/questions.json."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document  # noqa: E402

from app.config import Settings, get_settings  # noqa: E402
from app.llm_factory import LLMUnavailableError, check_llm_ready, describe_llm  # noqa: E402
from app.logging_setup import setup_logging  # noqa: E402
from app.memory import ConversationMemory  # noqa: E402
from app.rag_chain import QueryOptions, RAGPipeline, RAGResponse  # noqa: E402
from app.reranker import Reranker  # noqa: E402
from app.retrieval import HybridRetriever  # noqa: E402
from app.vectorstore import EmptyIndexError, load_vectorstore  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = PROJECT_ROOT / "data" / "eval" / "questions.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CATEGORY_ORDER = ["single_fact", "keyword", "paraphrased", "multi_document", "follow_up", "out_of_scope", "small_talk"]


def normalize(text: str) -> str:
    """Lower-case and drop thousands separators / currency so '₹7,500' matches '7500'."""
    text = text.lower().replace(",", "").replace("₹", " ").replace("rs.", " ")
    return " ".join(text.split())


@dataclass
class TurnResult:
    item_id: str
    category: str
    turn: int
    question: str
    standalone: str
    answer: str
    sources: list[str]
    context_files: list[str]
    expect_not_found: bool
    not_found: bool
    expect_small_talk: bool
    small_talk: bool
    gate_reason: str | None
    missing_facts: list[list[str]] = field(default_factory=list)
    source_ok: bool = True
    retrieval_hit: bool = True
    seconds: float = 0.0

    @property
    def passed(self) -> bool:
        if self.expect_small_talk:
            return self.small_talk
        if self.small_talk:
            return False
        if self.expect_not_found:
            return self.not_found and not self.sources
        return not self.not_found and not self.missing_facts and self.source_ok


def check_turn(item: dict, index: int, turn: dict, response: RAGResponse, seconds: float) -> TurnResult:
    expected_sources = set(turn.get("expected_sources", []))
    cited = [source.file for source in response.sources]
    context_files = list(dict.fromkeys(c.document.metadata["source"] for c in response.context))
    answer = normalize(response.answer)
    return TurnResult(
        item_id=item["id"],
        category=item["category"],
        turn=index,
        question=turn["question"],
        standalone=response.standalone_question,
        answer=response.answer,
        sources=[source.label for source in response.sources],
        context_files=context_files,
        expect_not_found=turn.get("expect_not_found", False),
        not_found=response.not_found,
        expect_small_talk=turn.get("expect_small_talk", False),
        small_talk=response.small_talk,
        gate_reason=response.gate_reason,
        missing_facts=[
            group for group in turn.get("expected_facts", []) if not any(normalize(alt) in answer for alt in group)
        ],
        source_ok=not expected_sources or bool(expected_sources & set(cited)),
        retrieval_hit=not expected_sources or bool(expected_sources & set(context_files)),
        seconds=round(seconds, 1),
    )


def run_full(settings: Settings, items: list[dict], options: QueryOptions) -> list[TurnResult]:
    check_llm_ready(settings)
    pipeline = RAGPipeline(settings)
    results: list[TurnResult] = []
    for item in items:
        memory = ConversationMemory(settings.memory_window_turns)
        for index, turn in enumerate(item["turns"], start=1):
            started = time.perf_counter()
            response = pipeline.ask(turn["question"], memory, options)
            result = check_turn(item, index, turn, response, time.perf_counter() - started)
            results.append(result)
            print(f"  {'PASS' if result.passed else 'FAIL'}  {item['id']}.{index}  {turn['question']}  ({result.seconds}s)")
    return results


def summary_rows(results: list[TurnResult]) -> list[tuple[str, int, int]]:
    rows = []
    for category in CATEGORY_ORDER:
        subset = [r for r in results if r.category == category]
        if subset:
            rows.append((category, sum(r.passed for r in subset), len(subset)))
    rows.append(("TOTAL", sum(r.passed for r in results), len(results)))
    return rows


def turn_notes(r: TurnResult) -> list[str]:
    """Why a turn failed, in plain words."""
    notes = []
    if r.missing_facts:
        notes.append("missing expected facts " + ", ".join("/".join(g) for g in r.missing_facts))
    if not r.source_ok:
        notes.append("expected source not cited")
    if not r.retrieval_hit:
        notes.append("expected source not retrieved")
    if r.expect_not_found and not r.not_found:
        notes.append("should have answered 'not found'")
    return notes


def turn_markdown(r: TurnResult) -> list[str]:
    """The report section for one question and its answer."""
    lines = [f"### {r.item_id}.{r.turn} [{r.category}] {'PASS' if r.passed else 'FAIL'}", "", f"**Q:** {r.question}", ""]
    if r.standalone != r.question:
        lines += [f"*Rewritten for search:* {r.standalone}", ""]
    lines += ["**A:** " + r.answer.replace("\n", "  \n"), ""]
    if r.sources:
        lines += ["**Sources:** " + "; ".join(r.sources), ""]
    if r.gate_reason:
        lines += [f"*Relevance gate:* {r.gate_reason}", ""]
    notes = turn_notes(r)
    if notes:
        lines += [f"*Check:* {'; '.join(notes)}", ""]
    return [*lines, f"*Time:* {r.seconds}s", ""]


def write_report(results: list[TurnResult], settings: Settings, options: QueryOptions, seconds: float) -> Path:
    OUTPUT_DIR.mkdir(exist_ok=True)
    in_scope = [r for r in results if not r.expect_not_found and not r.expect_small_talk]
    lines = [
        "# Evaluation results: sample inputs and outputs",
        "",
        f"Generated {datetime.now():%Y-%m-%d %H:%M} by `python scripts/run_eval.py` from "
        f"`data/eval/questions.json`. Every answer below is real output from the assistant.",
        "",
        "## Configuration",
        "",
        f"- LLM: `{describe_llm(settings)}` (temperature {settings.llm_temperature})",
        f"- Embeddings: `{settings.embedding_model}`; reranker: `{settings.reranker_model}`",
        f"- Retrieval: `{options.retrieval_mode}` ({settings.hybrid_method}), reranking "
        f"{'on' if options.rerank_enabled else 'off'}, {options.candidate_k} candidates -> top {options.final_k}",
        f"- Gate threshold: reranker score < {settings.rerank_score_threshold} -> \"not found\"",
        f"- Total run time: {seconds / 60:.1f} min for {len(results)} turns",
        "",
        "## Summary",
        "",
        "| Category | Passed | Total |",
        "|---|---|---|",
    ]
    lines += [f"| {name} | {passed} | {total} |" for name, passed, total in summary_rows(results)]
    lines += [
        "",
        f"- Retrieval hit rate (an expected source was in the final context): "
        f"{sum(r.retrieval_hit for r in in_scope)}/{len(in_scope)} in-scope turns",
        f"- Correct citation (an expected source was cited): {sum(r.source_ok for r in in_scope)}/{len(in_scope)}",
        f"- Out-of-scope refused: {sum(r.passed for r in results if r.expect_not_found)}"
        f"/{sum(r.expect_not_found for r in results)} "
        f"({sum(bool(r.gate_reason) for r in results if r.expect_not_found)} stopped by the relevance gate "
        "before the LLM was called)",
        "",
        "## Every question and answer",
        "",
    ]
    for result in results:
        lines += turn_markdown(result)

    report = OUTPUT_DIR / "sample_outputs.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    (OUTPUT_DIR / "eval_results.json").write_text(
        json.dumps([r.__dict__ | {"passed": r.passed} for r in results], indent=2), encoding="utf-8"
    )
    return report


RETRIEVAL_CONFIGS = [
    ("vector only", "vector", False),
    ("vector + rerank", "vector", True),
    ("hybrid (RRF)", "hybrid", False),
    ("hybrid + rerank", "hybrid", True),
]


def answer_rank(documents: list[Document], fact_groups: list[list[str]]) -> int | None:
    """1-based rank of the first chunk containing every expected fact, or None."""
    for rank, document in enumerate(documents, start=1):
        text = normalize(document.page_content)
        if all(any(normalize(alt) in text for alt in group) for group in fact_groups):
            return rank
    return None


def run_retrieval_only(settings: Settings, items: list[dict]) -> None:
    """How high each retrieval configuration ranks the answer-bearing chunk. No LLM."""
    store = load_vectorstore(settings)
    if store is None:
        raise EmptyIndexError("The index is empty: run `python -m app.ingest` first.")
    retriever = HybridRetriever(store, settings)
    reranker = Reranker(settings.reranker_model)
    turns = [
        turn
        for item in items
        if item["category"] != "follow_up"
        for turn in item["turns"][:1]
        if turn.get("expected_facts") and answer_rank(retriever.bm25.chunks, turn["expected_facts"])
    ]
    print(f"\nRank of the answer-bearing chunk ({len(turns)} single-chunk questions, no LLM):\n")
    print(f"{'configuration':18}{'rank 1':>10}{'top 3':>10}{'top 5':>10}{'MRR':>8}")
    for label, mode, rerank in RETRIEVAL_CONFIGS:
        ranks = []
        for turn in turns:
            candidates = retriever.retrieve(turn["question"], mode, settings.candidate_k)
            ranked = reranker.rerank(turn["question"], candidates, len(candidates)) if rerank else candidates
            ranks.append(answer_rank([c.document for c in ranked], turn["expected_facts"]))
        within = [lambda r, n=n: r is not None and r <= n for n in (1, 3, 5)]
        counts = [sum(test(r) for r in ranks) for test in within]
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        print(f"{label:18}" + "".join(f"{c:>6}/{len(ranks):<3}" for c in counts) + f"{mrr:>8.2f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true", help="compare retrieval configs without the LLM")
    parser.add_argument("--ids", help="comma-separated item ids to run, e.g. C01,O01")
    parser.add_argument("--mode", choices=["vector", "hybrid"], help="retrieval mode (default from .env)")
    parser.add_argument("--no-rerank", action="store_true", help="disable reranking")
    args = parser.parse_args()

    setup_logging(level="WARNING")
    settings = get_settings()
    items = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))["items"]
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [item for item in items if item["id"] in wanted]

    try:
        if args.retrieval_only:
            run_retrieval_only(settings, items)
            return 0
        options = QueryOptions.from_settings(settings)
        if args.mode:
            options.retrieval_mode = args.mode
        if args.no_rerank:
            options.rerank_enabled = False
        print(f"Running {sum(len(i['turns']) for i in items)} turns with {describe_llm(settings)}...")
        started = time.perf_counter()
        results = run_full(settings, items, options)
        report = write_report(results, settings, options, time.perf_counter() - started)
    except (LLMUnavailableError, EmptyIndexError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print()
    for name, passed, total in summary_rows(results):
        print(f"  {name:15} {passed}/{total}")
    print(f"\nReport written to {report.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
