from dataclasses import dataclass

import httpx


@dataclass(slots=True)
class VLMSection:
    heading_path: str
    page_num: int
    content: str


@dataclass(slots=True)
class VLMParseResult:
    title: str
    page_count: int
    sections: list[VLMSection]


class ExternalVLMClient:
    def __init__(self, api_url: str, api_key: str = "", model: str = "", timeout: float = 120.0) -> None:
        self._api_url = api_url
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    async def parse(self, filename: str, content: bytes) -> VLMParseResult:
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        files = {"file": (filename, content)}
        data = {"model": self._model} if self._model else {}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(self._api_url, headers=headers, files=files, data=data)
            resp.raise_for_status()
            payload = resp.json()
        sections = [
            VLMSection(
                heading_path=str(item.get("heading_path", "")),
                page_num=max(1, int(item.get("page_num", 1))),
                content=str(item.get("content", "")),
            )
            for item in payload.get("sections") or []
        ]
        return VLMParseResult(
            title=str(payload.get("title", filename)),
            page_count=max(1, int(payload.get("page_count", 1))),
            sections=sections,
        )
