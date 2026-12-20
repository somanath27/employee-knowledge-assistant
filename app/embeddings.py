"""Local embedding model (no API key, runs on CPU)."""

from __future__ import annotations

import logging
from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def get_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    """Load the embedding model once per process."""
    logger.info("Loading embedding model %s (first run downloads it)", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
