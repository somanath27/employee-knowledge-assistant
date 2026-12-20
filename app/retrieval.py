"""Candidate retrieval: vector search, BM25 keyword search, and hybrid fusion."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from app.config import HybridMethod, RetrievalMode, Settings
from app.vectorstore import all_chunks, distance_to_similarity

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"\w+")
BM25_K1 = 1.5
BM25_B = 0.75


@dataclass
class ScoredChunk:
    """A chunk with every score the pipeline computed for it."""

    document: Document
    vector_score: float | None = None
    bm25_score: float | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None

    @property
    def chunk_id(self) -> str:
        return self.document.metadata["chunk_id"]


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens. 'HR-LV-004' -> ['hr', 'lv', '004']."""
    return TOKEN_PATTERN.findall(text.lower())


class BM25Index:
    """Keyword index over all chunks (rebuilt in memory when the app starts)."""

    def __init__(self, chunks: list[Document]) -> None:
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks], k1=BM25_K1, b=BM25_B)

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        """Top-k chunks by BM25 score; chunks sharing no query word are dropped."""
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i], float(scores[i])) for i in ranked if scores[i] > 0]


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int) -> dict[str, float]:
    """RRF: score(id) = sum over lists of 1 / (k + rank), rank starting at 1."""
    fused: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return fused


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    """Scale scores to 0..1. If all scores are equal, every item gets 1.0."""
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    if high == low:
        return {key: 1.0 for key in scores}
    return {key: (value - low) / (high - low) for key, value in scores.items()}


def weighted_fusion(score_maps: list[dict[str, float]], weights: list[float]) -> dict[str, float]:
    """Weighted sum of min-max-normalised scores; a list that missed a chunk adds 0."""
    fused: dict[str, float] = {}
    for scores, weight in zip(score_maps, weights, strict=True):
        for chunk_id, value in min_max_normalize(scores).items():
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight * value
    return fused


class HybridRetriever:
    """Runs vector and/or BM25 search and fuses the results."""

    def __init__(self, store: FAISS, settings: Settings) -> None:
        self.store = store
        self.settings = settings
        self.bm25 = BM25Index(all_chunks(store))
        logger.info("BM25 index built over %d chunks", len(self.bm25.chunks))

    def vector_search(self, query: str, k: int) -> list[ScoredChunk]:
        results = self.store.similarity_search_with_score(query, k=k)
        return [
            ScoredChunk(document=doc, vector_score=float(distance_to_similarity(distance)))
            for doc, distance in results
        ]

    def keyword_search(self, query: str, k: int) -> list[ScoredChunk]:
        return [ScoredChunk(document=doc, bm25_score=score) for doc, score in self.bm25.search(query, k)]

    def retrieve(
        self,
        query: str,
        mode: RetrievalMode,
        candidate_k: int,
        method: HybridMethod | None = None,
    ) -> list[ScoredChunk]:
        """Return up to `candidate_k` candidates, best first."""
        vector_hits = self.vector_search(query, candidate_k)
        if mode == "vector":
            for hit in vector_hits:
                hit.fused_score = hit.vector_score or 0.0
            return vector_hits

        keyword_hits = self.keyword_search(query, candidate_k)
        merged: dict[str, ScoredChunk] = {hit.chunk_id: hit for hit in vector_hits}
        for hit in keyword_hits:
            if hit.chunk_id in merged:
                merged[hit.chunk_id].bm25_score = hit.bm25_score
            else:
                merged[hit.chunk_id] = hit

        method = method or self.settings.hybrid_method
        if method == "rrf":
            fused = reciprocal_rank_fusion(
                [[h.chunk_id for h in vector_hits], [h.chunk_id for h in keyword_hits]],
                k=self.settings.rrf_k,
            )
        else:
            fused = weighted_fusion(
                [
                    {h.chunk_id: h.vector_score for h in vector_hits},
                    {h.chunk_id: h.bm25_score for h in keyword_hits},
                ],
                [self.settings.vector_weight, self.settings.bm25_weight],
            )
        for chunk_id, hit in merged.items():
            hit.fused_score = fused.get(chunk_id, 0.0)

        ranked = sorted(merged.values(), key=lambda h: h.fused_score, reverse=True)
        return ranked[:candidate_k]
