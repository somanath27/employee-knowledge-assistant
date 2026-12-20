"""Generate the sample PDF and DOCX documents for the fictional company."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from docx import Document as DocxDocument
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCES_DIR = PROJECT_ROOT / "scripts" / "sample_doc_sources"
OUTPUT_DIR = PROJECT_ROOT / "data" / "documents"

COMPANY = "Employee Policy Library"
DISCLAIMER = (
    "Sample document created for a training project. "
    "Fictional content: not the policy of any real organisation."
)
PAGE_BREAK = "---pagebreak---"

OUTPUT_FORMATS = {
    "Leave_Policy": "pdf",
    "IT_Security_Acceptable_Use_Policy": "pdf",
    "Benefits_Guide": "pdf",
    "Information_Security_Incident_Procedure": "pdf",
    "Employee_Handbook": "docx",
    "Travel_and_Expense_Policy": "docx",
    "Code_of_Conduct": "docx",
}


@dataclass
class Block:
    """One piece of document content."""

    kind: str
    text: str = ""


@dataclass
class SourceDoc:
    """A parsed source document."""

    title: str
    meta: str
    blocks: list[Block] = field(default_factory=list)

    @property
    def code(self) -> str:
        match = re.search(r"code:\s*([A-Z]+-[A-Z]+-\d+)", self.meta)
        return match.group(1) if match else ""


def parse_source(path: Path) -> SourceDoc:
    """Parse a `.src.md` file into a SourceDoc."""
    title, meta = "", ""
    blocks: list[Block] = []
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            blocks.append(Block("paragraph", " ".join(paragraph)))
            paragraph.clear()

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            flush_paragraph()
        elif line.startswith("# ") and not title:
            title = line[2:].strip()
        elif line.startswith("> ") and not meta:
            meta = line[2:].strip()
        elif line == PAGE_BREAK:
            flush_paragraph()
            blocks.append(Block("pagebreak"))
        elif line.startswith("## "):
            flush_paragraph()
            blocks.append(Block("heading", line[3:].strip()))
        elif line.startswith("- "):
            flush_paragraph()
            blocks.append(Block("bullet", line[2:].strip()))
        elif re.match(r"^\d+\.\s", line):
            flush_paragraph()
            blocks.append(Block("number", re.sub(r"^\d+\.\s", "", line)))
        else:
            paragraph.append(line)
    flush_paragraph()

    if not title:
        raise ValueError(f"{path.name}: the first line must be '# Title'.")
    return SourceDoc(title=title, meta=meta, blocks=blocks)


def _pdf_safe(text: str) -> str:
    """Escape XML characters; use 'Rs.' because the built-in PDF fonts lack the rupee glyph."""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return text.replace("₹", "Rs. ")


def write_pdf(doc: SourceDoc, out_path: Path) -> None:
    """Render a SourceDoc as a multi-page A4 PDF."""
    styles = getSampleStyleSheet()
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10.5, leading=15, spaceAfter=6)
    meta_style = ParagraphStyle("Meta", parent=body, textColor="#555555", fontSize=9.5)

    story: list = [Paragraph(_pdf_safe(doc.title), styles["Title"])]
    if doc.meta:
        story.append(Paragraph(_pdf_safe(f"{COMPANY} | {doc.meta}"), meta_style))
    story += [Paragraph(f"<i>{_pdf_safe(DISCLAIMER)}</i>", meta_style), Spacer(1, 0.4 * cm)]

    list_items: list[ListItem] = []
    list_kind = ""

    def flush_list() -> None:
        nonlocal list_items, list_kind
        if list_items:
            bullet_type = "1" if list_kind == "number" else "bullet"
            story.append(ListFlowable(list_items, bulletType=bullet_type, leftIndent=14))
            list_items, list_kind = [], ""

    for block in doc.blocks:
        if block.kind in ("bullet", "number"):
            if list_kind and list_kind != block.kind:
                flush_list()
            list_kind = block.kind
            list_items.append(ListItem(Paragraph(_pdf_safe(block.text), body)))
            continue
        flush_list()
        if block.kind == "heading":
            story.append(Paragraph(_pdf_safe(block.text), styles["Heading2"]))
        elif block.kind == "paragraph":
            story.append(Paragraph(_pdf_safe(block.text), body))
        elif block.kind == "pagebreak":
            story.append(PageBreak())
    flush_list()

    footer_text = f"{COMPANY} | {doc.code} | {doc.title}"

    def draw_footer(canvas, pdf) -> None:  # noqa: ANN001
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(2 * cm, 1.2 * cm, footer_text)
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {pdf.page}")
        canvas.restoreState()

    pdf = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        title=doc.title,
        author=COMPANY,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    pdf.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)


def write_docx(doc: SourceDoc, out_path: Path) -> None:
    """Render a SourceDoc as a Word document with real Heading styles."""
    document = DocxDocument()
    document.core_properties.title = doc.title
    document.core_properties.author = COMPANY

    document.add_heading(doc.title, level=0)
    if doc.meta:
        meta = document.add_paragraph()
        meta.add_run(f"{COMPANY} | {doc.meta}").italic = True
    document.add_paragraph().add_run(DISCLAIMER).italic = True

    for block in doc.blocks:
        if block.kind == "heading":
            document.add_heading(block.text, level=1)
        elif block.kind == "paragraph":
            document.add_paragraph(block.text)
        elif block.kind == "bullet":
            document.add_paragraph(block.text, style="List Bullet")
        elif block.kind == "number":
            document.add_paragraph(block.text, style="List Number")

    document.save(str(out_path))


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for stem, fmt in OUTPUT_FORMATS.items():
        source_path = SOURCES_DIR / f"{stem}.src.md"
        doc = parse_source(source_path)
        out_path = OUTPUT_DIR / f"{stem}.{fmt}"
        if fmt == "pdf":
            write_pdf(doc, out_path)
        else:
            write_docx(doc, out_path)
        print(f"  wrote {out_path.relative_to(PROJECT_ROOT)}")
    print(f"Done: {len(OUTPUT_FORMATS)} documents generated in {OUTPUT_DIR.relative_to(PROJECT_ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
