"""Second-stage reranking with a local cross-encoder."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Protocol

from sentence_transformers import CrossEncoder

from app.retrieval import ScoredChunk

logger = logging.getLogger(__name__)


class PairScorer(Protocol):
    """Anything that scores (query, text) pairs. Lets tests use a fake model."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]: ...


@lru_cache(maxsize=2)
def load_cross_encoder(model_name: str) -> CrossEncoder:
    """Load the cross-encoder once per process."""
    logger.info("Loading reranker %s (first run downloads it)", model_name)
    return CrossEncoder(model_name, device="cpu")


class Reranker:
    """Scores candidates with a cross-encoder and keeps the best ones."""

    def __init__(self, model_name: str | None = None, scorer: PairScorer | None = None) -> None:
        if scorer is None and model_name is None:
            raise ValueError("Give a model_name or a scorer.")
        self._scorer = scorer if scorer is not None else load_cross_encoder(model_name)

    def rerank(self, query: str, candidates: list[ScoredChunk], top_n: int) -> list[ScoredChunk]:
        """Return the `top_n` candidates with the highest cross-encoder scores."""
        if not candidates:
            return []
        pairs = [(query, chunk.document.page_content) for chunk in candidates]
        scores = self._scorer.predict(pairs)
        for chunk, score in zip(candidates, scores, strict=True):
            chunk.rerank_score = float(score)
        ranked = sorted(candidates, key=lambda c: c.rerank_score, reverse=True)
        return ranked[:top_n]
