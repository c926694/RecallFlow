from dataclasses import dataclass
from typing import Protocol

import httpx

from app.common.text import normalize_whitespace, search_terms


@dataclass(slots=True)
class RerankScore:
    index: int
    score: float


class RerankProvider(Protocol):
    # 对候选文档列表按查询相关性重排并返回索引与分数列表
    async def rerank(self, query: str, docs: list[str]) -> list[RerankScore]: ...


def _char_bigrams(terms: list[str], bigrams: list[str]) -> list[str]:
    result = list(bigrams)
    for term in terms:
        for i in range(1, len(term)):
            result.append(term[i - 1 : i + 1])
    return result


def _coverage(query_feats: list[str], doc_feats: list[str]) -> float:
    if not query_feats:
        return 0.0
    doc_set = set(doc_feats)
    unique_query = set(query_feats)
    hits = sum(1 for item in unique_query if item in doc_set)
    return hits / len(unique_query)


class LocalFeatureReranker:
    async def rerank(self, query: str, docs: list[str]) -> list[RerankScore]:
        q_norm = normalize_whitespace(query).lower()
        q_terms, q_bi = search_terms(q_norm)
        q_bigrams = _char_bigrams(q_terms, q_bi)
        scores: list[RerankScore] = []
        for idx, doc in enumerate(docs):
            d_norm = normalize_whitespace(doc).lower()
            d_terms, d_bi = search_terms(d_norm)
            cov = _coverage(q_terms, d_terms)
            bi_cov = _coverage(q_bigrams, _char_bigrams(d_terms, d_bi))
            score = 0.56 * cov + 0.24 * bi_cov
            if q_norm and q_norm in d_norm:
                pos = d_norm.index(q_norm)
                score += 0.15 + 0.05 / (1.0 + pos / 100.0)
            scores.append(RerankScore(index=idx, score=min(1.0, score)))
        return scores


class RemoteReranker:
    def __init__(self, api_url: str, api_key: str, model: str, api_format: str = "compatible", timeout: float = 45.0) -> None:
        self._api_url = api_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._api_format = api_format
        self._timeout = timeout

    async def rerank(self, query: str, docs: list[str]) -> list[RerankScore]:
        if not docs:
            return []
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            if self._api_format == "tei":
                url = self._api_url if self._api_url.endswith("/rerank") else f"{self._api_url}/rerank"
                resp = await client.post(url, headers=headers, json={"query": query, "texts": docs})
                resp.raise_for_status()
                items = resp.json()
                return [RerankScore(index=int(item["index"]), score=float(item["score"])) for item in items]

            url = self._api_url if self._api_url.endswith("/rerank") else f"{self._api_url}/rerank"
            resp = await client.post(
                url,
                headers=headers,
                json={"model": self._model, "query": query, "documents": docs, "top_n": len(docs)},
            )
            resp.raise_for_status()
            results = resp.json().get("results") or []
            return [RerankScore(index=int(item["index"]), score=float(item["relevance_score"])) for item in results]
