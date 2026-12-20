"""Ask questions from the command line, as ONE conversation (memory is kept)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.llm_factory import LLMUnavailableError, check_llm_ready  # noqa: E402
from app.logging_setup import setup_logging  # noqa: E402
from app.memory import ConversationMemory  # noqa: E402
from app.rag_chain import QueryOptions, RAGPipeline, RAGResponse  # noqa: E402
from app.vectorstore import EmptyIndexError  # noqa: E402


def print_response(response: RAGResponse, show_context: bool) -> None:
    if response.standalone_question != response.question:
        print(f"  (searched for: {response.standalone_question})")
    print(f"\nA: {response.formatted()}")
    if response.gate_reason:
        print(f"  [gate] {response.gate_reason}")
    if show_context:
        print("\n  Context sent to the LLM:")
        for number, chunk in enumerate(response.context, start=1):
            meta = chunk.document.metadata
            rerank = f"{chunk.rerank_score:.2f}" if chunk.rerank_score is not None else "-"
            print(f"   [{number}] {meta['chunk_id']}  rerank={rerank}  fused={chunk.fused_score:.4f}")
    timings = ", ".join(f"{k} {v:.1f}s" for k, v in response.timings.items())
    print(f"  ({timings})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions", nargs="+", help="one or more questions, asked in order")
    parser.add_argument("--mode", choices=["vector", "hybrid"], help="retrieval mode (default from .env)")
    parser.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder reranker")
    parser.add_argument("--show-context", action="store_true", help="print the chunks sent to the LLM")
    args = parser.parse_args()

    setup_logging(level="WARNING")
    settings = get_settings()
    options = QueryOptions.from_settings(settings)
    if args.mode:
        options.retrieval_mode = args.mode
    if args.no_rerank:
        options.rerank_enabled = False

    try:
        check_llm_ready(settings)
        pipeline = RAGPipeline(settings)
    except (LLMUnavailableError, EmptyIndexError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    memory = ConversationMemory(settings.memory_window_turns)
    for question in args.questions:
        print(f"\nQ: {question}")
        try:
            response = pipeline.ask(question, memory, options)
        except LLMUnavailableError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print_response(response, args.show_context)
    return 0


if __name__ == "__main__":
    sys.exit(main())
