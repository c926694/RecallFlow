import re

from app.core.rag.parser.base import SectionBuilder
from app.core.rag.types import ParsedDocument

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


class MarkdownParser:
    async def parse(self, filename: str, content: bytes) -> ParsedDocument:
        text = content.decode("utf-8", errors="replace").lstrip("\ufeff")
        builder = SectionBuilder()
        heading_stack: list[tuple[int, str]] = []
        buf: list[str] = []
        in_fence = False

        def flush() -> None:
            if buf:
                path = " > ".join(h for _, h in heading_stack)
                builder.add(path, 1, "\n".join(buf))
                buf.clear()

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
                buf.append(line)
                continue
            if not in_fence:
                m = _HEADING_RE.match(stripped)
                if m:
                    flush()
                    level = len(m.group(1))
                    heading_text = f"{m.group(1)} {m.group(2).strip()}"
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, heading_text))
                    continue
            buf.append(line)
        flush()
        return builder.finish(filename, 1)
