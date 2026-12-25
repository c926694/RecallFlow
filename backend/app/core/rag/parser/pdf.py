import asyncio
from collections import Counter
from typing import Any, Protocol

import pymupdf

from app.core.rag.parser.base import SectionBuilder
from app.core.rag.types import ParsedDocument


class VLMParserProtocol(Protocol):
    # 可选外部多模态视觉解析接口，用于纯扫描图片 PDF
    async def parse(self, filename: str, content: bytes) -> Any: ...


def _format_markdown_table(rows: list[list[str | None]]) -> str:
    cleaned = [[(cell or "").replace("\n", " ").strip() for cell in row] for row in rows if any(cell for cell in row)]
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    normalized = [r + [""] * (width - len(r)) for r in cleaned]
    header = "| " + " | ".join(normalized[0]) + " |"
    sep = "| " + " | ".join(["---"] * width) + " |"
    body = ["| " + " | ".join(r) + " |" for r in normalized[1:]]
    return "\n".join([header, sep] + body)


def _parse_pdf_sync(filename: str, content: bytes) -> ParsedDocument:
    doc = pymupdf.open(stream=content, filetype="pdf")
    try:
        page_count = len(doc)
        if page_count == 0:
            return SectionBuilder().finish(filename, 1)

        # 1. 统计全文正文字号众数，用于自动识别各级标题
        size_counter: Counter[float] = Counter()
        page_blocks: list[list[tuple[str, float, bool]]] = []
        page_tables: list[list[str]] = []

        for page in doc:
            lines_on_page: list[tuple[str, float, bool]] = []
            text_dict = page.get_text("dict")
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = "".join(str(s.get("text", "")) for s in spans).strip()
                    if not line_text:
                        continue
                    max_size = max(round(float(s.get("size", 10.0)), 1) for s in spans)
                    is_bold = any(bool(int(s.get("flags", 0)) & 16) for s in spans)
                    lines_on_page.append((line_text, max_size, is_bold))
                    size_counter[max_size] += len(line_text)
            page_blocks.append(lines_on_page)

            tables_md: list[str] = []
            found_tables = page.find_tables()
            if found_tables and found_tables.tables:
                for tbl in found_tables.tables:
                    md = _format_markdown_table(tbl.extract())
                    if md:
                        tables_md.append(md)
            page_tables.append(tables_md)

        body_size = size_counter.most_common(1)[0][0] if size_counter else 10.0
        builder = SectionBuilder(title=str(doc.metadata.get("title") or ""))
        heading_stack: list[tuple[int, str]] = []

        # 2. 逐页还原标题层级树、正文与内嵌表格
        for page_idx, lines in enumerate(page_blocks, start=1):
            current_lines: list[str] = []

            def flush_current() -> None:
                if current_lines:
                    path = " > ".join(h for _, h in heading_stack)
                    builder.add(path, page_idx, "\n".join(current_lines))
                    current_lines.clear()

            for text, size, is_bold in lines:
                level = 0
                if len(text) <= 80:
                    if size >= body_size + 5.0:
                        level = 1
                    elif size >= body_size + 2.5:
                        level = 2
                    elif size >= body_size + 1.0 or (is_bold and size >= body_size and len(text) <= 45):
                        level = 3

                if level > 0:
                    flush_current()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    prefix = "#" * level
                    heading_stack.append((level, f"{prefix} {text}"))
                else:
                    current_lines.append(text)

            for table_md in page_tables[page_idx - 1]:
                current_lines.append(table_md)
            flush_current()

        return builder.finish(filename, page_count)
    finally:
        doc.close()


class NativePDFParser:
    def __init__(self, vlm: VLMParserProtocol | None = None) -> None:
        self._vlm = vlm

    async def parse(self, filename: str, content: bytes) -> ParsedDocument:
        parsed = await asyncio.to_thread(_parse_pdf_sync, filename, content)
        if parsed.sections:
            return parsed
        if self._vlm is not None:
            vlm_res = await self._vlm.parse(filename, content)
            builder = SectionBuilder(title=vlm_res.title)
            for sec in vlm_res.sections:
                builder.add(sec.heading_path, sec.page_num, sec.content)
            return builder.finish(filename, vlm_res.page_count)
        raise ValueError("PDF 未提取到文本层，请上传含文本层的 PDF 或配置外部 VLM 解析服务")
