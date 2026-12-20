"""The full question-answering pipeline."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.config import RetrievalMode, Settings
from app.llm_factory import LLMUnavailableError, get_chat_model
from app.intents import CLARIFY_REPLY, REPLIES, is_short_unclear, small_talk_kind
from app.memory import ConversationMemory, condense_question, needs_rewrite
from app.prompts import ANSWER_PROMPT, NOT_FOUND_MESSAGE, NOT_FOUND_REPLY
from app.reranker import Reranker
from app.retrieval import HybridRetriever, ScoredChunk
from app.vectorstore import EmptyIndexError, load_vectorstore

logger = logging.getLogger(__name__)

CITATION_MARKER = re.compile(r"\[(\d+)\]")
MIN_TERM_LENGTH = 3
MIN_CITED_SUPPORT = 0.5
STOP_WORDS = frozenset(
    "the and for are can may any you your with this that from will not per each their they them its was were "
    "has have had been into than then also must should only all other who what when where which how".split()
)
NOT_FOUND_PREFIX = NOT_FOUND_MESSAGE.split(".")[0].lower()


@dataclass
class QueryOptions:
    """Per-question settings the UI can change (defaults come from .env)."""

    retrieval_mode: RetrievalMode
    rerank_enabled: bool
    candidate_k: int
    final_k: int

    @classmethod
    def from_settings(cls, settings: Settings) -> QueryOptions:
        return cls(
            retrieval_mode=settings.retrieval_mode,
            rerank_enabled=settings.rerank_enabled,
            candidate_k=settings.candidate_k,
            final_k=settings.final_k,
        )


@dataclass(frozen=True)
class Source:
    """One cited location: a file plus page (PDF) or section (DOCX/MD)."""

    file: str
    page: int | None = None
    section: str | None = None

    @property
    def label(self) -> str:
        if self.page is not None:
            return f"{self.file} (p.{self.page})"
        if self.section:
            return f"{self.file} ({self.section})"
        return self.file

    @classmethod
    def from_chunk(cls, chunk: ScoredChunk) -> Source:
        """PDFs are cited by page; DOCX and Markdown by section."""
        meta = chunk.document.metadata
        page = meta.get("page")
        return cls(file=meta["source"], page=page, section=None if page is not None else meta.get("section"))


@dataclass
class RAGResponse:
    """Everything produced while answering one question."""

    question: str
    standalone_question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    context: list[ScoredChunk] = field(default_factory=list)
    candidates: list[ScoredChunk] = field(default_factory=list)
    not_found: bool = False
    small_talk: bool = False
    gate_reason: str | None = None
    timings: dict[str, float] = field(default_factory=dict)

    def formatted(self) -> str:
        """Answer followed by a 'Sources:' list, as shown to the user."""
        if not self.sources:
            return self.answer
        lines = "\n".join(f"- {source.label}" for source in self.sources)
        return f"{self.answer}\n\nSources:\n{lines}"


def format_context(chunks: list[ScoredChunk]) -> str:
    """Number each chunk and label it with its source, for the answer prompt."""
    blocks = [
        f"[{number}] Source: {Source.from_chunk(chunk).label}\n{chunk.document.page_content}"
        for number, chunk in enumerate(chunks, start=1)
    ]
    return "\n\n".join(blocks)


def cited_sources(answer: str, context: list[ScoredChunk]) -> list[Source]:
    """Sources for the context chunks the answer actually used."""
    text = CITATION_MARKER.sub("", answer)
    support = _support_scores(text, context)
    best = max(support, default=0.0)
    best_chunks = [chunk for chunk, score in zip(context, support, strict=True) if best and score == best]

    numbers = [int(n) for n in CITATION_MARKER.findall(answer)]
    cited = [n - 1 for n in numbers if 1 <= n <= len(context)]
    used = [context[i] for i in cited]
    if used and best and max(support[i] for i in cited) < MIN_CITED_SUPPORT * best:
        logger.info("Cited excerpts don't support the answer; citing the best-supported excerpt instead")
        used = best_chunks
    if not used:
        used = best_chunks or context[:1]
    return list(dict.fromkeys(Source.from_chunk(chunk) for chunk in used))


def _evidence_terms(text: str) -> set[str]:
    """Content words (3+ letters, not stop words) and figures ("1,00,000" -> "100000")."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text)
        if (token.isdigit() or len(token) >= MIN_TERM_LENGTH) and token not in STOP_WORDS
    }


def _support_scores(answer: str, context: list[ScoredChunk]) -> list[float]:
    """For each chunk: sum over shared terms of 1 / (number of chunks containing the term)."""
    answer_terms = _evidence_terms(answer)
    chunk_terms = [_evidence_terms(chunk.document.page_content) & answer_terms for chunk in context]
    frequency = {term: sum(term in terms for terms in chunk_terms) for term in answer_terms}
    return [sum(1.0 / frequency[term] for term in terms) for terms in chunk_terms]


def is_not_found(answer: str) -> bool:
    return answer.strip().lower().startswith(NOT_FOUND_PREFIX)


@dataclass
class PreparedQuery:
    """Everything decided before the LLM writes the answer (steps 1-4)."""

    question: str
    standalone_question: str
    history: list
    candidates: list[ScoredChunk]
    context: list[ScoredChunk]
    gate_reason: str | None
    llm: BaseChatModel
    timings: dict[str, float] = field(default_factory=dict)


StepCallback = Callable[[str], None]


class RAGPipeline:
    """Loads the index and models once; answers questions."""

    def __init__(
        self,
        settings: Settings,
        llm: BaseChatModel | None = None,
        reranker: Reranker | None = None,
        retriever: HybridRetriever | None = None,
    ) -> None:
        self.settings = settings
        if retriever is None:
            store = load_vectorstore(settings)
            if store is None or store.index.ntotal == 0:
                raise EmptyIndexError(
                    "The document index is empty. Add files to the documents folder and run "
                    "ingestion (`python -m app.ingest` or the sidebar button)."
                )
            retriever = HybridRetriever(store, settings)
        self.retriever = retriever
        self.reranker = reranker or Reranker(settings.reranker_model)
        self.llm = llm or get_chat_model(settings)

    def ask(
        self,
        question: str,
        memory: ConversationMemory,
        options: QueryOptions | None = None,
        llm: BaseChatModel | None = None,
    ) -> RAGResponse:
        """Answer `question` in the context of `memory`, and record the turn in it."""
        kind = small_talk_kind(question)
        if kind == "off_topic":
            return self._log(
                RAGResponse(
                    question=question,
                    standalone_question=question,
                    answer=REPLIES[kind],
                    not_found=True,
                    gate_reason="not a company-policy question; answered without searching",
                )
            )
        if kind:
            return RAGResponse(question=question, standalone_question=question, answer=REPLIES[kind], small_talk=True)
        prepared = self.prepare(question, memory, options, llm)
        answer = None if prepared.gate_reason else "".join(self.stream_answer(prepared))
        return self.finalize(prepared, answer, memory)

    def prepare(
        self,
        question: str,
        memory: ConversationMemory,
        options: QueryOptions | None = None,
        llm: BaseChatModel | None = None,
        on_step: StepCallback | None = None,
    ) -> PreparedQuery:
        """Steps 1-4. `llm` overrides the default model (the UI's model picker)."""
        question = question.strip()
        if not question:
            raise ValueError("Please type a question.")
        options = options or QueryOptions.from_settings(self.settings)
        llm = llm or self.llm
        notify = on_step or (lambda _step: None)
        timings: dict[str, float] = {}

        started = time.perf_counter()
        history = memory.recent_messages()
        if history and needs_rewrite(question):
            notify("rewrite")
        standalone = condense_question(llm, history, question)
        timings["rewrite"] = time.perf_counter() - started

        notify("retrieve")
        started = time.perf_counter()
        candidates = self.retriever.retrieve(standalone, options.retrieval_mode, options.candidate_k)
        timings["retrieval"] = time.perf_counter() - started

        started = time.perf_counter()
        if options.rerank_enabled:
            notify("rerank")
            context = self.reranker.rerank(standalone, list(candidates), options.final_k)
        else:
            context = candidates[: options.final_k]
        timings["rerank"] = time.perf_counter() - started

        gate_reason = self._gate(context, candidates, options)
        if gate_reason:
            logger.info("Gate closed for %r: %s", standalone, gate_reason)
        return PreparedQuery(question, standalone, history, candidates, context, gate_reason, llm, timings)

    def stream_answer(self, prepared: PreparedQuery) -> Iterator[str]:
        """Step 5: yield the grounded answer piece by piece as the LLM writes it."""
        chain = ANSWER_PROMPT | prepared.llm | StrOutputParser()
        inputs = {
            "context": format_context(prepared.context),
            "history": prepared.history,
            "question": prepared.standalone_question,
        }
        started = time.perf_counter()
        try:
            yield from chain.stream(inputs)
        except Exception as exc:
            logger.exception("LLM call failed")
            hint = " Is Ollama running (`ollama serve`)?" if "Ollama" in type(prepared.llm).__name__ else ""
            raise LLMUnavailableError(f"The language model did not respond: {exc}.{hint}") from exc
        prepared.timings["generation"] = time.perf_counter() - started

    def finalize(self, prepared: PreparedQuery, answer: str | None, memory: ConversationMemory) -> RAGResponse:
        """Step 6: build the response with citations, and record the turn in memory."""
        response = RAGResponse(
            question=prepared.question,
            standalone_question=prepared.standalone_question,
            answer=NOT_FOUND_REPLY,
            context=prepared.context,
            candidates=prepared.candidates,
            gate_reason=prepared.gate_reason,
            timings=prepared.timings,
            not_found=True,
        )
        answer = (answer or "").strip()
        if answer and not prepared.gate_reason and not is_not_found(answer):
            response.answer, response.not_found = answer, False
            response.sources = cited_sources(answer, prepared.context)
        elif is_short_unclear(prepared.question):
            response.answer = CLARIFY_REPLY
            return self._log(response)
        memory.add_turn(prepared.question, response.answer)
        return self._log(response)

    def _gate(self, context: list[ScoredChunk], candidates: list[ScoredChunk], options: QueryOptions) -> str | None:
        """Return why the gate is closed, or None if the context looks relevant."""
        if not context:
            return "no candidate chunks were retrieved"
        if options.rerank_enabled:
            best = max(c.rerank_score for c in context if c.rerank_score is not None)
            threshold = self.settings.rerank_score_threshold
            if best < threshold:
                return f"best reranker score {best:.2f} is below the threshold {threshold:.2f}"
            return None
        vector_scores = [c.vector_score for c in candidates if c.vector_score is not None]
        best = max(vector_scores, default=0.0)
        threshold = self.settings.vector_similarity_threshold
        if best < threshold:
            return f"best vector similarity {best:.2f} is below the threshold {threshold:.2f}"
        return None

    @staticmethod
    def _log(response: RAGResponse) -> RAGResponse:
        logger.info(
            "Answered %r | not_found=%s | sources=%s | timings=%s",
            response.standalone_question,
            response.not_found,
            [s.label for s in response.sources],
            {k: round(v, 2) for k, v in response.timings.items()},
        )
        return response
