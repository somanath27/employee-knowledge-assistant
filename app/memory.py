"""Conversation memory and follow-up question rewriting."""

from __future__ import annotations

import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser

from app.prompts import CONDENSE_PROMPT

logger = logging.getLogger(__name__)

MAX_REWRITE_CHARS = 400
MAX_TRANSCRIPT_ANSWER_CHARS = 300
CITATION_MARKER = re.compile(r"\[\d+\]")
REFERENCE = re.compile(
    r"\b(it|its|that|this|these|those|they|them|their|same|above|previous|also|too|else|instead|then)\b"
    r"|^(and|but|so|or|what about|how about|what if)\b",
    re.IGNORECASE,
)
MIN_STANDALONE_WORDS = 6


class ConversationMemory:
    """Chat history for one conversation, with a sliding window."""

    def __init__(self, window_turns: int) -> None:
        self.window_turns = window_turns
        self._messages: list[BaseMessage] = []

    def add_turn(self, question: str, answer: str) -> None:
        """Store one user question and the assistant's answer."""
        self._messages += [HumanMessage(content=question), AIMessage(content=answer)]

    def recent_messages(self) -> list[BaseMessage]:
        """The last `window_turns` question/answer pairs (2 messages per turn)."""
        if self.window_turns <= 0:
            return []
        return self._messages[-2 * self.window_turns :]

    def clear(self) -> None:
        self._messages = []

    @property
    def is_empty(self) -> bool:
        return not self._messages


def format_transcript(history: list[BaseMessage]) -> str:
    """'User: ...' / 'Assistant: ...' lines for the rewrite prompt."""
    lines = []
    for message in history:
        role = "User" if isinstance(message, HumanMessage) else "Assistant"
        text = CITATION_MARKER.sub("", str(message.content)).strip()
        if len(text) > MAX_TRANSCRIPT_ANSWER_CHARS:
            text = text[:MAX_TRANSCRIPT_ANSWER_CHARS].rsplit(" ", 1)[0] + " ..."
        lines.append(f"{role}: {text}")
    return "\n".join(lines)


def needs_rewrite(question: str) -> bool:
    """Does this follow-up depend on the conversation?"""
    words = re.findall(r"\w+", question)
    return len(words) < MIN_STANDALONE_WORDS or bool(REFERENCE.search(question.strip()))


def is_usable_rewrite(text: str) -> bool:
    """A rewrite must be a single, reasonably short question, not an answer."""
    return bool(text) and len(text) <= MAX_REWRITE_CHARS and text.endswith("?") and not CITATION_MARKER.search(text)


def condense_question(llm: BaseChatModel, history: list[BaseMessage], question: str) -> str:
    """Rewrite `question` as a standalone question using `history`."""
    if not history:
        return question
    if not needs_rewrite(question):
        logger.info("Follow-up %r is already standalone; no rewrite needed", question)
        return question
    fallback = _previous_question_plus(history, question)

    chain = CONDENSE_PROMPT | llm | StrOutputParser()
    try:
        rewritten = chain.invoke({"transcript": format_transcript(history), "question": question})
    except Exception as exc:
        logger.warning("Question rewrite failed (%s); searching with %r", exc, fallback)
        return fallback

    rewritten = rewritten.strip().strip('"').strip()
    if not is_usable_rewrite(rewritten):
        logger.warning("Ignoring unusable rewrite %r; searching with %r", rewritten[:80], fallback)
        return fallback
    logger.info("Rewrote follow-up %r -> %r", question, rewritten)
    return rewritten


def _previous_question_plus(history: list[BaseMessage], question: str) -> str:
    previous = [str(m.content) for m in history if isinstance(m, HumanMessage)]
    return f"{previous[-1]} {question}" if previous else question
