import json

from bs4 import BeautifulSoup

from app.core.rag.parser.base import SectionBuilder
from app.core.rag.types import ParsedDocument


class TextAndHtmlParser:
    async def parse(self, filename: str, content: bytes) -> ParsedDocument:
        lower = filename.lower()
        raw = content.decode("utf-8", errors="replace").lstrip("\ufeff")
        if lower.endswith((".html", ".htm")):
            return self._parse_html(filename, raw)
        if lower.endswith(".json"):
            return self._parse_json(filename, raw)
        builder = SectionBuilder()
        builder.add("", 1, raw)
        return builder.finish(filename, 1)

    def _parse_html(self, filename: str, raw: str) -> ParsedDocument:
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        builder = SectionBuilder(title=title)
        heading_stack: list[tuple[int, str]] = []
        buf: list[str] = []

        def flush() -> None:
            if buf:
                path = " > ".join(h for _, h in heading_stack)
                builder.add(path, 1, "\n".join(buf))
                buf.clear()

        root = soup.body or soup
        for elem in root.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "table"], recursive=True):
            text = elem.get_text(" ", strip=True)
            if not text:
                continue
            if elem.name in {"h1", "h2", "h3", "h4"}:
                flush()
                level = int(elem.name[1])
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, f"{'#' * level} {text}"))
            else:
                buf.append(text)
        flush()
        if not builder._sections:
            builder.add("", 1, root.get_text("\n", strip=True))
        return builder.finish(filename, 1)

    def _parse_json(self, filename: str, raw: str) -> ParsedDocument:
        builder = SectionBuilder()
        data = json.loads(raw)
        if isinstance(data, list):
            for idx, item in enumerate(data, start=1):
                if isinstance(item, dict):
                    q = str(item.get("question") or item.get("title") or f"条目 {idx}")
                    a = str(item.get("answer") or item.get("content") or json.dumps(item, ensure_ascii=False))
                    builder.add(f"# {q}", 1, f"{q}\n{a}")
                else:
                    builder.add(f"# 条目 {idx}", 1, str(item))
        else:
            builder.add("", 1, json.dumps(data, ensure_ascii=False, indent=2))
        return builder.finish(filename, 1)
