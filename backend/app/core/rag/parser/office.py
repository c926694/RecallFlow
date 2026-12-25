import asyncio
import csv
import io

from docx import Document as DocxDocument
from openpyxl import load_workbook

from app.core.rag.parser.base import SectionBuilder
from app.core.rag.types import ParsedDocument


def _parse_docx_sync(filename: str, content: bytes) -> ParsedDocument:
    doc = DocxDocument(io.BytesIO(content))
    builder = SectionBuilder()
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            path = " > ".join(h for _, h in heading_stack)
            builder.add(path, 1, "\n".join(buf))
            buf.clear()

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if style_name.startswith("heading"):
            flush()
            digits = "".join(ch for ch in style_name if ch.isdigit())
            level = max(1, min(6, int(digits))) if digits else 1
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, f"{'#' * level} {text}"))
        else:
            buf.append(text)

    for table in doc.tables:
        rows = [[cell.text.replace("\n", " ").strip() for cell in row.cells] for row in table.rows]
        if rows:
            width = max(len(r) for r in rows)
            norm = [r + [""] * (width - len(r)) for r in rows]
            md = "\n".join(
                [
                    "| " + " | ".join(norm[0]) + " |",
                    "| " + " | ".join(["---"] * width) + " |",
                    *["| " + " | ".join(r) + " |" for r in norm[1:]],
                ]
            )
            buf.append(md)

    flush()
    return builder.finish(filename, 1)


def _rows_to_markdown(rows: list[list[str]]) -> str:
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    norm = [r + [""] * (width - len(r)) for r in rows]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    return "\n".join([header, sep] + body)


def _parse_csv_sync(filename: str, content: bytes) -> ParsedDocument:
    text = content.decode("utf-8", errors="replace").lstrip("\ufeff")
    rows = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text)) if any(c.strip() for c in row)]
    builder = SectionBuilder()
    if rows:
        builder.add("# 数据表", 1, _rows_to_markdown(rows))
    return builder.finish(filename, 1)


def _parse_xlsx_sync(filename: str, content: bytes) -> ParsedDocument:
    wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    builder = SectionBuilder()
    try:
        for idx, sheet_name in enumerate(wb.sheetnames, start=1):
            ws = wb[sheet_name]
            rows: list[list[str]] = []
            for row in ws.iter_rows(values_only=True):
                str_row = ["" if cell is None else str(cell).strip() for cell in row]
                if any(str_row):
                    rows.append(str_row)
            if rows:
                builder.add(f"# {sheet_name}", idx, _rows_to_markdown(rows))
        return builder.finish(filename, max(1, len(wb.sheetnames)))
    finally:
        wb.close()


class OfficeParser:
    async def parse(self, filename: str, content: bytes) -> ParsedDocument:
        lower = filename.lower()
        if lower.endswith(".docx"):
            return await asyncio.to_thread(_parse_docx_sync, filename, content)
        if lower.endswith(".csv"):
            return await asyncio.to_thread(_parse_csv_sync, filename, content)
        return await asyncio.to_thread(_parse_xlsx_sync, filename, content)
