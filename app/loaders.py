"""Load PDF, DOCX, TXT and Markdown files into LangChain `Document`s."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document as DocxDocument
from langchain_core.documents import Document
from pypdf import PdfReader

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")
MARKDOWN_HEADING = re.compile(r"^#{1,6} (.*)$")
PDF_SECTION_HEADING = re.compile(r"^(\d{1,2})\. (\S.{1,70})$")
PDF_BULLET = re.compile(r"^[\x7f\u2022\u25aa\uf0b7] ?")
DOCUMENT_CODE = re.compile(r"\b[A-Z]{2,4}-[A-Z]{2,4}-\d{3}\b")
DOCUMENT_CODE_SEARCH_CHARS = 400


class DocumentLoadError(Exception):
    """A file could not be turned into text. The message explains why."""


@dataclass
class LoadResult:
    """Outcome of loading a folder: the documents plus a per-file report."""

    documents: list[Document] = field(default_factory=list)
    loaded_files: list[str] = field(default_factory=list)
    failed_files: dict[str, str] = field(default_factory=dict)


def discover_files(folder: Path) -> list[Path]:
    """Return every candidate file under `folder`, sorted, skipping hidden and lock files."""
    if not folder.is_dir():
        raise FileNotFoundError(f"Documents folder not found: {folder}")
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and not path.name.startswith((".", "~$"))
    )


def load_file(path: Path, root: Path) -> list[Document]:
    """Load one file into Documents. Raises DocumentLoadError if it can't be read."""
    suffix = path.suffix.lower()
    loader = _LOADERS.get(suffix)
    if loader is None:
        raise DocumentLoadError(
            f"unsupported file type '{suffix or '(none)'}'; supported: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    if path.stat().st_size == 0:
        raise DocumentLoadError("file is empty")

    source = path.relative_to(root).as_posix()
    try:
        documents = loader(path)
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise DocumentLoadError(f"could not be read ({type(exc).__name__}: {exc})") from exc

    documents = [doc for doc in documents if doc.page_content.strip()]
    if not documents:
        raise DocumentLoadError("no extractable text (is it a scanned or image-only file?)")

    metadata = {"source": source, "file_type": suffix.lstrip(".")}
    code = DOCUMENT_CODE.search(documents[0].page_content[:DOCUMENT_CODE_SEARCH_CHARS])
    if code:
        metadata["doc_code"] = code.group(0)
    for doc in documents:
        doc.metadata.update(metadata)
    return documents


def load_folder(folder: Path, files: list[Path] | None = None) -> LoadResult:
    """Load every file (or just `files`) under `folder`, never stopping on a bad file."""
    result = LoadResult()
    for path in files if files is not None else discover_files(folder):
        name = path.relative_to(folder).as_posix()
        try:
            docs = load_file(path, root=folder)
        except DocumentLoadError as exc:
            logger.warning("Skipped %s: %s", name, exc)
            result.failed_files[name] = str(exc)
            continue
        result.documents.extend(docs)
        result.loaded_files.append(name)
        logger.info("Loaded %s (%d part%s)", name, len(docs), "" if len(docs) == 1 else "s")
    return result


def _load_pdf(path: Path) -> list[Document]:
    """One Document per (page, section), with a 1-based page number for citations."""
    reader = PdfReader(str(path))
    if reader.is_encrypted and not reader.decrypt(""):
        raise DocumentLoadError("PDF is password-protected")

    documents: list[Document] = []
    section, last_number = "", 0
    for page_number, page in enumerate(reader.pages, start=1):
        lines: list[str] = []
        for raw_line in (page.extract_text() or "").splitlines():
            line = PDF_BULLET.sub("- ", raw_line.strip())
            match = PDF_SECTION_HEADING.match(line)
            if match and int(match.group(1)) == last_number + 1 and not line.endswith("."):
                documents.append(_pdf_part(lines, page_number, section))
                section, last_number, lines = line, int(match.group(1)), []
            lines.append(line)
        documents.append(_pdf_part(lines, page_number, section))
    return documents


def _pdf_part(lines: list[str], page: int, section: str) -> Document:
    metadata: dict = {"page": page}
    if section:
        metadata["section"] = section
    return Document(page_content="\n".join(lines).strip(), metadata=metadata)


def _load_docx(path: Path) -> list[Document]:
    """One Document per heading section, so citations can name the section."""
    document = DocxDocument(str(path))
    sections: list[tuple[str, list[str]]] = [("", [])]
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = paragraph.style.name if paragraph.style is not None else ""
        if style == "Title":
            continue
        if style.startswith("Heading"):
            sections.append((text, []))
        else:
            sections[-1][1].append(text)
    return [_section_document(heading, lines) for heading, lines in sections if lines]


def _load_markdown(path: Path) -> list[Document]:
    """Split on Markdown headings; the top-level '# Title' is not a section."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in _read_text(path).splitlines():
        match = MARKDOWN_HEADING.match(line.strip())
        if match and not line.startswith("# "):
            sections.append((match.group(1).strip(), []))
        elif not match:
            sections[-1][1].append(line)
    return [_section_document(heading, lines) for heading, lines in sections if "".join(lines).strip()]


def _load_txt(path: Path) -> list[Document]:
    """Plain text is one Document; the chunker splits it."""
    return [Document(page_content=_read_text(path))]


def _section_document(heading: str, lines: list[str]) -> Document:
    body = "\n".join(lines).strip()
    content = f"{heading}\n{body}" if heading else body
    metadata = {"section": heading} if heading else {}
    return Document(page_content=content, metadata=metadata)


def _read_text(path: Path) -> str:
    """Read UTF-8 text, falling back to Latin-1 so odd encodings still load."""
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        logger.warning("%s is not UTF-8; reading it as Latin-1", path.name)
        return path.read_text(encoding="latin-1")


_LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_txt,
    ".md": _load_markdown,
}
