import hashlib
import math
from typing import Protocol

import httpx

from app.common.text import search_terms
from app.infra.vector.pgvector import STORAGE_EMBEDDING_DIM, adapt_embedding, l2_normalize

QWEN3_QUERY_INSTRUCT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
BGE_ZH_QUERY_INSTRUCT = "为这个句子生成表示以用于检索相关文章："


class EmbeddingProvider(Protocol):
    # 生成文本列表对应的标准维度向量，is_query 为 True 时按模型规范附加查询指令前缀
    async def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]: ...


def _fnv1a_64(data: bytes) -> int:
    digest = hashlib.blake2b(data, digest_size=8).digest()
    return int.from_bytes(digest, "big", signed=False)


class LocalHashEmbedder:
    def __init__(self, dimension: int = STORAGE_EMBEDDING_DIM) -> None:
        self._dim = dimension or STORAGE_EMBEDDING_DIM

    # 生成确定性特征哈希向量，兼顾中文分词、二元组与英文词项
    async def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            counts: dict[str, int] = {}
            terms, bigrams = search_terms(text)
            for term in terms:
                key = f"word:{term}"
                counts[key] = counts.get(key, 0) + 1
            for bg in bigrams:
                key = f"bi:{bg}"
                counts[key] = counts.get(key, 0) + 1
            prev = ""
            for ch in text.lower():
                if ch.isspace():
                    prev = ""
                    continue
                k1 = f"one:{ch}"
                counts[k1] = counts.get(k1, 0) + 1
                if prev:
                    k2 = f"two:{prev}{ch}"
                    counts[k2] = counts.get(k2, 0) + 1
                prev = ch

            buckets = [0.0] * self._dim
            for feature, count in counts.items():
                weight = 1.0 + math.log(float(count))
                if feature.startswith("word:"):
                    weight *= 3.0
                elif feature.startswith("bi:"):
                    weight *= 2.0
                h = _fnv1a_64(feature.encode("utf-8"))
                if (h >> 63) != 0:
                    weight = -weight
                buckets[h % self._dim] += weight
            vectors.append(l2_normalize(buckets))
        return vectors


class OpenAIEmbeddingProvider:
    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        target_dim: int = STORAGE_EMBEDDING_DIM,
        timeout: float = 60.0,
    ) -> None:
        self._api_url = api_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._target_dim = target_dim
        self._timeout = timeout

    def _format_inputs(self, texts: list[str], is_query: bool) -> list[str]:
        if not is_query:
            return texts
        lowered = self._model.lower()
        # Qwen3-Embedding 与 BGE-ZH-v1.5 检索查询侧附加官方推荐指令前缀，BGE-M3 不需要前缀
        if "qwen3-embedding" in lowered:
            return [f"{QWEN3_QUERY_INSTRUCT}{t}" for t in texts]
        if "bge-" in lowered and "zh" in lowered and "m3" not in lowered:
            return [f"{BGE_ZH_QUERY_INSTRUCT}{t}" for t in texts]
        return texts

    async def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        if not texts:
            return []
        url = self._api_url if self._api_url.endswith("/embeddings") else f"{self._api_url}/embeddings"
        body: dict[str, object] = {
            "model": self._model,
            "input": self._format_inputs(texts, is_query=is_query),
        }
        lowered = self._model.lower()
        if "qwen3" in lowered or "text-embedding-3" in lowered:
            body["dimensions"] = self._target_dim
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            payload = resp.json()
        items = sorted(payload["data"], key=lambda x: int(x["index"]))
        return [adapt_embedding([float(v) for v in item["embedding"]], self._target_dim) for item in items]
