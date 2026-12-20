"""FAISS vector store with incremental (hash-based) ingestion."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from app.chunking import split_documents
from app.config import Settings
from app.embeddings import get_embeddings
from app.loaders import discover_files, load_folder

logger = logging.getLogger(__name__)

INDEX_DIR_NAME = "faiss_index"
MANIFEST_NAME = "manifest.json"
INDEX_FORMAT_VERSION = 3


class EmptyIndexError(RuntimeError):
    """Raised when a question is asked before any document has been indexed."""


@dataclass
class IngestReport:
    """What one ingestion run did, for the CLI and the UI."""

    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    total_files: int = 0
    total_chunks: int = 0
    seconds: float = 0.0
    rebuilt: bool = False

    @property
    def changed(self) -> bool:
        return bool(self.added or self.updated or self.removed)


@dataclass
class ChangePlan:
    """Which files need work, by comparing current hashes with the manifest."""

    to_add: list[str]
    to_update: list[str]
    to_remove: list[str]
    unchanged: list[str]


def distance_to_similarity(distance: float) -> float:
    """Convert FAISS squared-L2 distance between unit vectors to cosine similarity."""
    return 1.0 - distance / 2.0


def file_hash(path: Path) -> str:
    """SHA-256 of the file's bytes: changes whenever the content changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan_changes(known: dict[str, dict], hashes: dict[str, str]) -> ChangePlan:
    """Compare the manifest (`known`) with the current files' hashes."""
    return ChangePlan(
        to_add=sorted(name for name in hashes if name not in known),
        to_update=sorted(name for name in hashes if name in known and known[name]["hash"] != hashes[name]),
        to_remove=sorted(name for name in known if name not in hashes),
        unchanged=sorted(name for name in hashes if name in known and known[name]["hash"] == hashes[name]),
    )


def _manifest_path(settings: Settings) -> Path:
    return settings.vectorstore_dir / MANIFEST_NAME


def _index_signature(settings: Settings) -> dict:
    """Settings that, if changed, make the existing vectors invalid."""
    return {
        "index_format": INDEX_FORMAT_VERSION,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }


def _read_manifest(settings: Settings) -> dict:
    path = _manifest_path(settings)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Manifest unreadable (%s); the index will be rebuilt", exc)
        return {}


def _write_manifest(settings: Settings, files: dict[str, dict]) -> None:
    manifest = {
        "signature": _index_signature(settings),
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files,
    }
    _manifest_path(settings).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_vectorstore(settings: Settings) -> FAISS | None:
    """Load the saved FAISS index, or return None if there is none yet."""
    index_dir = settings.vectorstore_dir / INDEX_DIR_NAME
    if not (index_dir / "index.faiss").exists() or not (index_dir / "index.pkl").exists():
        return None
    return FAISS.load_local(
        str(index_dir),
        get_embeddings(settings.embedding_model),
        allow_dangerous_deserialization=True,  # the index is only ever written by this app
    )


def all_chunks(store: FAISS) -> list[Document]:
    """Every chunk in the store, in index order (used to build BM25)."""
    return [store.docstore.search(doc_id) for doc_id in store.index_to_docstore_id.values()]


def _save(store: FAISS | None, settings: Settings, files: dict[str, dict]) -> None:
    index_dir = settings.vectorstore_dir / INDEX_DIR_NAME
    if store is None or store.index.ntotal == 0:
        shutil.rmtree(index_dir, ignore_errors=True)
    else:
        store.save_local(str(index_dir))
    _write_manifest(settings, files)


def _previous_state(settings: Settings, rebuild: bool) -> tuple[dict[str, dict], FAISS | None, bool]:
    """Return (manifest files, loaded store, rebuilt?) to start the sync from."""
    manifest = _read_manifest(settings)
    if manifest and manifest.get("signature") != _index_signature(settings):
        logger.info("Index settings changed (format, embedding model or chunking): rebuilding the index")
        rebuild = True
    if rebuild:
        shutil.rmtree(settings.vectorstore_dir / INDEX_DIR_NAME, ignore_errors=True)
        return {}, None, True

    known: dict[str, dict] = manifest.get("files", {})
    store = load_vectorstore(settings)
    if store is None and known:
        logger.warning("Manifest exists but the index is missing: re-indexing everything")
        known = {}
    return known, store, False


def _delete_chunks(store: FAISS | None, known: dict[str, dict], names: list[str]) -> None:
    """Remove every stored chunk of the given files from the index."""
    stale_ids = [chunk_id for name in names for chunk_id in known[name]["chunk_ids"]]
    if store is not None and stale_ids:
        store.delete(ids=stale_ids)


def _index_files(
    store: FAISS | None,
    settings: Settings,
    paths: dict[str, Path],
    hashes: dict[str, str],
    known: dict[str, dict],
    report: IngestReport,
) -> FAISS | None:
    """Load, chunk, embed and add the given files; record results in `known` and `report`."""
    loaded = load_folder(settings.documents_dir, files=list(paths.values()))
    report.failed = loaded.failed_files

    chunks_by_file: dict[str, list[Document]] = {}
    for chunk in split_documents(loaded.documents, settings.chunk_size, settings.chunk_overlap):
        chunks_by_file.setdefault(chunk.metadata["source"], []).append(chunk)

    for name in paths:
        file_chunks = chunks_by_file.get(name)
        was_known = name in known
        if not file_chunks:
            known.pop(name, None)
            continue
        ids = [chunk.metadata["chunk_id"] for chunk in file_chunks]
        if store is None:
            store = FAISS.from_documents(file_chunks, get_embeddings(settings.embedding_model), ids=ids)
        else:
            store.add_documents(file_chunks, ids=ids)
        known[name] = {"hash": hashes[name], "chunk_ids": ids}
        (report.updated if was_known else report.added).append(name)
    return store


def sync_index(settings: Settings, rebuild: bool = False) -> IngestReport:
    """Bring the vector store in line with the documents folder."""
    started = time.perf_counter()
    settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)
    known, store, rebuilt = _previous_state(settings, rebuild)

    root = settings.documents_dir
    current = {path.relative_to(root).as_posix(): path for path in discover_files(root)}
    hashes = {name: file_hash(path) for name, path in current.items()}
    plan = plan_changes(known, hashes)
    report = IngestReport(
        removed=plan.to_remove, unchanged=plan.unchanged, total_files=len(current), rebuilt=rebuilt
    )

    _delete_chunks(store, known, plan.to_remove + plan.to_update)
    for name in plan.to_remove:
        known.pop(name)

    pending = plan.to_add + plan.to_update
    if pending:
        store = _index_files(store, settings, {name: current[name] for name in pending}, hashes, known, report)

    if report.changed or rebuilt or not _manifest_path(settings).exists():
        _save(store, settings, known)

    report.total_chunks = store.index.ntotal if store is not None else 0
    report.seconds = round(time.perf_counter() - started, 2)
    logger.info("Ingest finished: %s", {k: v for k, v in asdict(report).items() if k != "unchanged"})
    return report
