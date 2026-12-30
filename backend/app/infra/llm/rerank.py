import asyncio
from dataclasses import dataclass
import math
from typing import Protocol

import httpx

from app.common.text import (
    GENERIC_DOMAIN_TERMS,
    extract_content_features,
    extract_latin_word_bigrams,
    normalize_whitespace,
)


@dataclass(slots=True)
class RerankScore:
    index: int
    score: float


class RerankProvider(Protocol):
    # 对候选文档列表按查询相关性重排并返回索引与分数列表
    async def rerank(self, query: str, docs: list[str]) -> list[RerankScore]: ...


def _set_coverage(query_feats: set[str], doc_feats: set[str]) -> float:
    if not query_feats:
        return 0.0
    hits = sum(1 for item in query_feats if item in doc_feats)
    return hits / len(query_feats)


class LocalFeatureReranker:
    async def rerank(self, query: str, docs: list[str]) -> list[RerankScore]:
        if not docs:
            return []
        if len(docs) >= 8:
            return await asyncio.to_thread(self._rerank_sync, query, docs)
        return self._rerank_sync(query, docs)

    def _rerank_sync(self, query: str, docs: list[str]) -> list[RerankScore]:
        # 1. 提取查询实词与词对，中英文查询分别使用对应的词对特征
        q_norm = normalize_whitespace(query).lower()
        q_content, q_specific, q_content_bi = extract_content_features(query)
        q_latin_bi = extract_latin_word_bigrams(query) if not q_content_bi else set()
        active_bi = q_content_bi or q_latin_bi

        # 2. 统计候选实词逆文档频率，增强专有名词、接口名与具体参数的区分度
        n_docs = len(docs)
        doc_features: list[tuple[str, set[str], set[str]]] = []
        df: dict[str, int] = {}
        for doc in docs:
            d_norm = normalize_whitespace(doc).lower()
            d_content, _, d_content_bi = extract_content_features(doc)
            for t in q_content:
                if t in d_content:
                    df[t] = df.get(t, 0) + 1
            d_bi = extract_latin_word_bigrams(doc) if q_latin_bi else d_content_bi
            doc_features.append((d_norm, d_content, d_bi))

        term_weights: dict[str, float] = {}
        for t in sorted(q_content):
            idf = math.log(1.0 + (n_docs + 1.0) / (df.get(t, 0) + 0.5))
            len_w = 1.2 if len(t) >= 3 else 1.0
            gen_w = 0.55 if t in GENERIC_DOMAIN_TERMS else 1.0
            term_weights[t] = idf * len_w * gen_w
        total_term_w = sum(term_weights.values())

        generic_bi: set[str] = set()
        for gt in q_content & GENERIC_DOMAIN_TERMS:
            for i in range(1, len(gt)):
                generic_bi.add(gt[i - 1 : i + 1])
        specific_bi = active_bi - generic_bi

        # 3. 结合覆盖率与原句匹配打分，并衰减没有命中核心实词或词对的候选
        scores: list[RerankScore] = []
        for idx, (d_norm, d_content, d_bi) in enumerate(doc_features):
            matched_term_w = sum(w for t, w in term_weights.items() if t in d_content)
            content_cov = matched_term_w / total_term_w if total_term_w else 0.0
            if active_bi:
                score = 0.62 * content_cov + 0.24 * _set_coverage(active_bi, d_bi)
            else:
                score = 0.86 * content_cov

            if q_norm and len(q_norm) >= 2 and q_norm in d_norm:
                pos = d_norm.index(q_norm)
                score += 0.15 + 0.05 / (1.0 + pos / 100.0)

            # 多实词问题若未命中核心专有词项或仅零星擦边泛词，衰减分数至阈值以下以抑制无答案误召
            if len(q_specific) >= 2:
                spec_hits = len(q_specific & d_content)
                spec_bi_cov = _set_coverage(specific_bi, d_bi)
                if spec_hits == 0 and spec_bi_cov < 0.20:
                    score *= 0.06
                elif spec_hits == 1 and len(q_specific) >= 4 and content_cov < 0.22 and spec_bi_cov < 0.18:
                    score *= 0.08
                elif spec_hits <= 2 and len(q_specific) >= 6 and content_cov < 0.19 and spec_bi_cov < 0.16:
                    score *= 0.18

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
