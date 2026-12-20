"""Split loaded documents into overlapping chunks for retrieval."""

from __future__ import annotations

from pathlib import PurePosixPath

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def document_title(source: str) -> str:
    """'Travel_and_Expense_Policy.docx' -> 'Travel and Expense Policy'."""
    return PurePosixPath(source).stem.replace("_", " ")


def split_documents(documents: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split documents into chunks with stable ids and citation metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
    )
    chunks: list[Document] = []
    counters: dict[str, int] = {}
    for piece in splitter.split_documents(documents):
        source = piece.metadata["source"]
        index = counters.get(source, 0)
        counters[source] = index + 1

        header = document_title(source)
        if piece.metadata.get("doc_code"):
            header += f" ({piece.metadata['doc_code']})"
        if piece.metadata.get("section"):
            header += f" | {piece.metadata['section']}"

        chunks.append(
            Document(
                page_content=f"[{header}]\n{piece.page_content.strip()}",
                metadata={**piece.metadata, "chunk_id": f"{source}::{index:04d}"},
            )
        )
    return chunks
