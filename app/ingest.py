"""Command-line ingestion: `python -m app.ingest [--rebuild]`."""

from __future__ import annotations

import argparse
import logging
import sys

from app.config import get_settings
from app.logging_setup import setup_logging
from app.vectorstore import IngestReport, sync_index

logger = logging.getLogger(__name__)


def format_report(report: IngestReport) -> str:
    """Human-readable summary of an ingestion run."""
    lines = [
        "Ingestion summary",
        f"  files in folder : {report.total_files}",
        f"  added           : {len(report.added)} {report.added or ''}",
        f"  updated         : {len(report.updated)} {report.updated or ''}",
        f"  removed         : {len(report.removed)} {report.removed or ''}",
        f"  unchanged       : {len(report.unchanged)}",
        f"  failed          : {len(report.failed)}",
    ]
    lines += [f"      - {name}: {reason}" for name, reason in report.failed.items()]
    lines += [
        f"  chunks in index : {report.total_chunks}",
        f"  time            : {report.seconds}s" + ("  (full rebuild)" if report.rebuilt else ""),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index company documents into the vector store.")
    parser.add_argument("--rebuild", action="store_true", help="delete the index and re-index everything")
    args = parser.parse_args(argv)

    setup_logging()
    settings = get_settings()
    try:
        report = sync_index(settings, rebuild=args.rebuild)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        print(f"Error: {exc}\nCreate the folder or set DOCUMENTS_DIR in .env.", file=sys.stderr)
        return 1

    print(format_report(report))
    if report.total_chunks == 0:
        print(f"\nWarning: the index is empty. Add PDF, DOCX, TXT or MD files to {settings.documents_dir}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
