import os
from typing import Protocol

from app.core.rag.types import ParsedDocument, ParsedSection

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".json", ".html", ".htm", ".csv", ".xlsx", ".xls", ".docx", ".pdf"}


class DocumentParser(Protocol):
    # 解析原始字节内容并返回带章节路径与页码的结构化文档
    async def parse(self, filename: str, content: bytes) -> ParsedDocument: ...


class SectionBuilder:
    def __init__(self, title: str = "") -> None:
        self._title = title
        self._sections: list[ParsedSection] = []
        self._cursor = 0

    def add(self, heading_path: str, page_num: int, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        start = self._cursor
        end = start + len(cleaned)
        self._cursor = end + 2
        self._sections.append(
            ParsedSection(
                heading_path=heading_path.strip(),
                page_num=max(1, page_num),
                content=cleaned,
                start_offset=start,
                end_offset=end,
            )
        )

    def finish(self, filename: str, page_count: int = 1) -> ParsedDocument:
        title = self._title.strip() or os.path.splitext(os.path.basename(filename))[0]
        max_page = max((s.page_num for s in self._sections), default=1)
        return ParsedDocument(
            title=title,
            page_count=max(1, page_count, max_page),
            sections=self._sections,
        )


def file_extension(filename: str) -> str:
    return os.path.splitext(filename.strip().lower())[1]
