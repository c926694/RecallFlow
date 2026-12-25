from dataclasses import dataclass

import httpx


@dataclass(slots=True)
class WebSearchItem:
    title: str
    url: str
    snippet: str


class WebSearchClient:
    def __init__(self, api_url: str = "", api_key: str = "", provider: str = "", timeout: float = 20.0) -> None:
        self._api_url = api_url.strip()
        self._api_key = api_key.strip()
        self._provider = provider.strip().lower()
        self._timeout = timeout

    async def search(self, query: str, top_k: int = 5) -> list[WebSearchItem]:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            if self._api_key and (self._provider == "tavily" or "tavily" in self._api_url):
                url = self._api_url or "https://api.tavily.com/search"
                resp = await client.post(url, json={"api_key": self._api_key, "query": query, "max_results": top_k})
                resp.raise_for_status()
                return [
                    WebSearchItem(title=str(i.get("title", "")), url=str(i.get("url", "")), snippet=str(i.get("content", "")))
                    for i in (resp.json().get("results") or [])[:top_k]
                ]

            if self._api_key and (self._provider == "serper" or "serper" in self._api_url):
                url = self._api_url or "https://google.serper.dev/search"
                resp = await client.post(url, headers={"X-API-KEY": self._api_key}, json={"q": query, "num": top_k})
                resp.raise_for_status()
                return [
                    WebSearchItem(title=str(i.get("title", "")), url=str(i.get("link", "")), snippet=str(i.get("snippet", "")))
                    for i in (resp.json().get("organic") or [])[:top_k]
                ]

            # 未配置外部搜索密钥时调用公开 Instant Answer 接口
            resp = await client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
            )
            resp.raise_for_status()
            data = resp.json()
            items: list[WebSearchItem] = []
            if data.get("AbstractText"):
                items.append(
                    WebSearchItem(
                        title=str(data.get("Heading", query)),
                        url=str(data.get("AbstractURL", "")),
                        snippet=str(data.get("AbstractText", "")),
                    )
                )
            for topic in data.get("RelatedTopics") or []:
                if isinstance(topic, dict) and topic.get("Text"):
                    items.append(
                        WebSearchItem(
                            title=str(topic.get("Text", ""))[:60],
                            url=str(topic.get("FirstURL", "")),
                            snippet=str(topic.get("Text", "")),
                        )
                    )
                if len(items) >= top_k:
                    break
            return items[:top_k]
