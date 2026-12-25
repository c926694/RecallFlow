from app.core.rag.parser.base import DocumentParser, SUPPORTED_EXTENSIONS, file_extension
from app.core.rag.parser.markdown import MarkdownParser
from app.core.rag.parser.office import OfficeParser
from app.core.rag.parser.pdf import NativePDFParser, VLMParserProtocol
from app.core.rag.parser.text import TextAndHtmlParser
from app.core.rag.types import ParsedDocument


class ParserRegistry:
    def __init__(self, vlm: VLMParserProtocol | None = None) -> None:
        md = MarkdownParser()
        office = OfficeParser()
        txt = TextAndHtmlParser()
        pdf = NativePDFParser(vlm=vlm)
        self._parsers: dict[str, DocumentParser] = {
            ".md": md,
            ".markdown": md,
            ".txt": txt,
            ".json": txt,
            ".html": txt,
            ".htm": txt,
            ".csv": office,
            ".xlsx": office,
            ".xls": office,
            ".docx": office,
            ".pdf": pdf,
        }

    def supports(self, filename: str) -> bool:
        return file_extension(filename) in SUPPORTED_EXTENSIONS

    async def parse(self, filename: str, content: bytes) -> ParsedDocument:
        ext = file_extension(filename)
        parser = self._parsers.get(ext)
        if parser is None:
            raise ValueError(f"不支持的文件类型: {ext}")
        return await parser.parse(filename, content)
